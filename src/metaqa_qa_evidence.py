"""Generative-QA grounding 2x2 (+ mitigation) on MetaQA (follow-up experiment, 2026-10-26).

Same questions, targets and metric as the closed-book SFT arms (random subset, target=expand,
Hits@1 on the 600/hop eval set), but with KG evidence in the prompt. The evidence is produced by
a FIXED retrieval rule that sees only the question (never the gold answers or the gold path):

    question -> template -> top-1 template path (index learned from train alignments, as in
    src/metaqa_path_exec.py) -> executed from the topic entity -> first `cap` reached entities

Training conditions (all on results/selection_runs/random.jsonl, 3,000 questions):
    plain     existing Qwen3-8B__random_e3_texpand_seed{0,1,2} (no new training)
    evidence  every question carries the evidence block            (random_qaev.jsonl)
    mix       a per-question Bernoulli(0.5) subset carries it      (random_qamix.jsonl)
    corrupt   every question carries a hop-matched DONOR question's evidence: same format and
              length distribution, wrong content (the format/length-matched twin of `evidence`,
              as splitbad/clarifybad are for split/clarify)             (random_qaevbad.jsonl)
              With --match-count the donor also shows the same NUMBER of entities (nearest count
              when no same-count row has a different block) and the bank is written as
              random_qaevbad2.jsonl.
              NOTE (2026-10-27): the v1 bank random_qaevbad.jsonl was built with a bug: donor blocks
              were read from the row list while it was being overwritten, so 1,528/3,000 rows carry
              the donor's donor's block (still same hop, never the row's own, wrong content; but the
              recorded donor_qid is wrong for them and only 1,470 distinct source blocks appear).
              Donor blocks are now read from an immutable pool of the rows' own retrievals; v1 and
              its trained adapters are kept unchanged for the record.
each tested closed-book (sft_train --eval, as usual) and with evidence (this module's `eval`).

Rows of the built subsets keep qid/question/answers unchanged and add `user_content` (the full
prompt) when evidence is shown; sft_train.py picks `user_content` up per row.

`eval` prompts carry the evidence block, so they need a larger prompt budget than the 160 tokens
every closed-book run used: --max-in (default 320) is passed to eval_metaqa.generate and recorded
in eval.json. (With 160, 160 of the 1,800 eval prompts were right-truncated, 110 of them losing
the assistant marker; the 2026-10-26 `__ev20` dirs are those truncated runs, superseded by
`__ev20_in320`.)

  python src/metaqa_qa_evidence.py build --mode evidence            # -> random_qaev.jsonl
  python src/metaqa_qa_evidence.py build --mode mix --mix-rate 0.5  # -> random_qamix.jsonl
  python src/metaqa_qa_evidence.py build --mode corrupt             # -> random_qaevbad.jsonl (hop-matched donors; NOT the v1 bank, see NOTE)
  python src/metaqa_qa_evidence.py build --mode corrupt --match-count  # -> random_qaevbad2.jsonl
  python src/metaqa_qa_evidence.py eval --run results/runs/<adapter> --model Qwen/Qwen3-8B
  python src/metaqa_qa_evidence.py reference                        # no-learning references
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import config
from eval_metaqa import (RAW_CAUSAL_USER, _causal_prompt, evaluate_records, load_model_tokenizer,
                         norm, sample_eval_set, score_one)
from load_metaqa import load_graph, load_name_index
from metaqa_path_exec import (candidate_items, load_template_paths, load_train_index,
                              question_template, sig_to_str)

EV_USER = ("Answer the movie question with only the answer name(s), comma-separated. "
           "Evidence: a knowledge-graph relation path retrieved for the question and the "
           "entities it reaches.\n"
           "Question: {q}\nRetrieved path: {path}\nReached entities: {cands}")
OUT_ROOT = config.RESULTS_DIR / "qa_evidence_evals"


class Retriever:
    """Fixed, gold-free evidence rule shared by build / eval / reference."""

    def __init__(self, cap: int):
        self.cap = cap
        self.g = load_graph()
        self.name_index = load_name_index()
        self.path_index = load_template_paths(max_paths_per_template=8)

    def __call__(self, rec: dict) -> tuple[str, list[str], bool]:
        sigs = self.path_index.get(question_template(rec), [])[:1]
        if not sigs:
            return "", [], False
        items, trunc = candidate_items(self.g, self.name_index, rec, sigs,
                                       candidate_cap_per_path=self.cap, max_nodes_per_step=5000)
        return sig_to_str(sigs[0]), [it["candidate"] for it in items], bool(trunc)


def format_content(question: str, path: str, cands: list[str]) -> str:
    return EV_USER.format(q=question, path=path or "none", cands="; ".join(cands) if cands else "none")


def evidence_stats(rows: list[dict], key_c: str, key_a: str) -> dict:
    c = Counter()
    for r in rows:
        gold = {norm(a) for a in r[key_a]}
        shown = {norm(x) for x in r[key_c]}
        c["n"] += 1
        c["has_path"] += bool(r.get("evidence_path"))
        c["any_gold"] += bool(gold & shown)
        c["all_gold"] += bool(gold) and gold <= shown
        c["exact"] += gold == shown
        c["n_cands"] += len(shown)
    n = max(1, c["n"])
    return {"n": c["n"], "has_path": c["has_path"] / n, "any_gold_in_evidence": c["any_gold"] / n,
            "all_gold_in_evidence": c["all_gold"] / n, "evidence_equals_gold": c["exact"] / n,
            "mean_n_evidence": c["n_cands"] / n}


def _hop_matched_donors(rows: list[dict], rng: random.Random,
                        match_count: bool = False) -> tuple[list[int], int]:
    """One donor row index per row: same hop, a different question, and a different evidence block
    (path or entity set). Rows of a group are put in a seeded random cycle and each row takes the next
    row along the cycle whose evidence differs from its own (so no row is its own donor).
    Groups are hops, or (hop, number of shown entities) when match_count; a row whose group has no
    other block falls back to the same-hop row with the nearest count (ties broken at random).
    Must be called BEFORE any row's evidence fields are overwritten. Returns (donors, n_fallback)."""
    donors: list[int | None] = [None] * len(rows)
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["hop"], len(r["evidence_cands"]) if match_count else -1)].append(i)

    def key(i: int) -> tuple:
        return rows[i]["evidence_path"], frozenset(norm(x) for x in rows[i]["evidence_cands"])

    n_fallback = 0
    for hop, cnt in sorted(groups):
        order = groups[(hop, cnt)][:]
        rng.shuffle(order)
        pos = {i: k for k, i in enumerate(order)}
        for i in order:
            for step in range(1, len(order)):
                j = order[(pos[i] + step) % len(order)]
                if key(j) != key(i):
                    donors[i] = j
                    break
            else:
                if not match_count:
                    raise RuntimeError(f"no hop-{hop} donor with different evidence for row {i}")
                near = sorted((abs(len(rows[j]["evidence_cands"]) - cnt), rng.random(), j)
                              for j in range(len(rows)) if rows[j]["hop"] == hop and key(j) != key(i))
                if not near:
                    raise RuntimeError(f"no hop-{hop} donor with different evidence for row {i}")
                donors[i] = near[0][2]
                n_fallback += 1
    assert all(d is not None for d in donors)
    return donors, n_fallback  # type: ignore[return-value]


def build(args) -> None:
    config.ensure_dirs()
    ret = Retriever(args.cap)
    by_qid = load_train_index()
    src = config.SELECTION_DIR / f"{args.policy}.jsonl"
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    rng = random.Random(args.seed)
    tag = {"evidence": "qaev", "mix": "qamix", "corrupt": "qaevbad"}[args.mode]
    if args.mode == "corrupt" and args.match_count:
        tag = "qaevbad2"
    out = config.SELECTION_DIR / f"{args.policy}_{tag}.jsonl"
    out_rows, missing = [], 0
    for r in rows:
        full = by_qid.get(r["qid"])
        if full is None:
            missing += 1
        rec = {**(full or {}), **r}          # subset's question/answers win; adds question_raw/topic
        path, cands, trunc = ret(rec)
        show = args.mode in ("evidence", "corrupt") or rng.random() < args.mix_rate
        row = {**r, "evidence_path": path, "evidence_cands": cands, "evidence_truncated": trunc,
               "evidence_shown": show}
        if show and args.mode != "corrupt":
            row["user_content"] = format_content(r["question"], path, cands)
        out_rows.append(row)
    n_fallback = 0
    if args.mode == "corrupt":
        # Wrong-content twin: the shown block is a hop-matched donor's (path, entities); the row's own
        # retrieval is kept under own_evidence_* for the record. The donor draw is seeded (--seed).
        # Every donor block is read from `pool`, a snapshot of the rows' OWN retrievals taken before
        # any row is overwritten (the v1 bank read from out_rows while overwriting it; see docstring).
        pool = [(r["evidence_path"], list(r["evidence_cands"]), r["evidence_truncated"]) for r in out_rows]
        donors, n_fallback = _hop_matched_donors(out_rows, random.Random(args.seed), args.match_count)
        for i, row in enumerate(out_rows):
            d_path, d_cands, d_trunc = pool[donors[i]]
            d = out_rows[donors[i]]
            row.update({"own_evidence_path": row["evidence_path"], "own_evidence_cands": row["evidence_cands"],
                        "evidence_path": d_path, "evidence_cands": d_cands,
                        "evidence_truncated": d_trunc, "evidence_corrupted": True,
                        "donor_qid": d["qid"], "donor_hop": d["hop"], "donor_n_cands": len(d_cands),
                        "user_content": format_content(row["question"], d_path, d_cands)})
        assert all((r["evidence_path"], r["evidence_cands"]) == (pool[donors[i]][0], pool[donors[i]][1])
                   for i, r in enumerate(out_rows)), "shown block must equal the recorded donor's own block"
    with open(out, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    shown = [r for r in out_rows if r["evidence_shown"]]
    meta = {"source": str(src), "mode": args.mode, "mix_rate": args.mix_rate if args.mode == "mix" else 1.0,
            "mix_seed": args.seed if args.mode == "mix" else None, "cap": args.cap,
            "rule": "template -> top-1 train-aligned template path -> execute from topic entity -> first cap entities",
            "rows": len(out_rows), "rows_with_evidence": len(shown), "missing_train_record": missing,
            "evidence_stats_all_rows": evidence_stats(out_rows, "evidence_cands", "answers"),
            "prompt_template": EV_USER}
    if args.mode == "corrupt":
        own_block = lambda r: (r["own_evidence_path"], tuple(r["own_evidence_cands"]))  # noqa: E731
        meta.update({"donor_seed": args.seed, "match_count": bool(args.match_count),
                     "donor_rule": ("same hop, same number of shown entities (nearest count when no "
                                    "same-count row has a different block), different question, "
                                    "different (path, entity set); seeded cycle within each (hop, count) "
                                    "group" if args.match_count else
                                    "same hop, different question, different (path, entity set); seeded cycle"),
                     "donor_blocks_from_immutable_pool": True,
                     "donor_count_fallbacks": n_fallback,
                     "donor_same_hop": sum(r["donor_hop"] == r["hop"] for r in out_rows) / len(out_rows),
                     "donor_is_self": sum(r["donor_qid"] == r["qid"] for r in out_rows),
                     "donor_same_count": sum(len(r["evidence_cands"]) == len(r["own_evidence_cands"])
                                             for r in out_rows) / len(out_rows),
                     "shown_block_equals_own": sum((r["evidence_path"], tuple(r["evidence_cands"])) == own_block(r)
                                                  for r in out_rows),
                     "distinct_donor_qids": len({r["donor_qid"] for r in out_rows}),
                     "distinct_shown_blocks": len({(r["evidence_path"], tuple(r["evidence_cands"])) for r in out_rows}),
                     "distinct_own_blocks": len({own_block(r) for r in out_rows}),
                     "own_evidence_stats": evidence_stats(out_rows, "own_evidence_cands", "answers"),
                     "mean_n_shown_vs_own": [sum(len(r["evidence_cands"]) for r in out_rows) / len(out_rows),
                                             sum(len(r["own_evidence_cands"]) for r in out_rows) / len(out_rows)]})
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[qa-evidence] wrote {out} ({len(out_rows)} rows, {len(shown)} with evidence)")
    print(json.dumps(meta, indent=2))
    for row in shown[:2]:
        print("--- sample prompt ---\n" + row["user_content"] + f"\n--- answers: {row['answers'][:4]}")


def _ev_records(ret: Retriever, n_per_hop: int) -> list[dict]:
    recs = []
    for rec in sample_eval_set(n_per_hop, seed=0):
        path, cands, trunc = ret(rec)
        recs.append({**rec, "question": format_content(rec["question"], path, cands),
                     "evidence_path": path, "evidence_cands": cands, "evidence_truncated": trunc})
    return recs


def _write(out_dir: Path, tag: str, res: dict, detail: list[dict], meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(json.dumps({"tag": tag, "metrics": res, "meta": meta}, indent=2),
                                       encoding="utf-8")
    (out_dir / "eval_detail.json").write_text(json.dumps(detail, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== {tag} ===\n" + json.dumps(res, indent=2) + f"\n[qa-evidence] wrote {out_dir}")


def eval_run(args) -> None:
    config.ensure_dirs()
    ret = Retriever(args.cap)
    recs = _ev_records(ret, args.n_per_hop)
    if args.run:
        model, tok = load_model_tokenizer(args.run, base_for_adapter=args.model, load_4bit=args.load_4bit)
        base_tag = args.run.rstrip("/").split("/")[-1]
    else:
        model, tok = load_model_tokenizer(args.model, load_4bit=args.load_4bit)
        base_tag = f"zeroshot_{args.model.split('/')[-1]}"
    tok.padding_side = "left"
    model.eval()
    tag = args.tag or f"{base_tag}__ev{args.cap}_in{args.max_in}"
    plen = [len(tok(_causal_prompt(tok, r["question"], RAW_CAUSAL_USER), add_special_tokens=False).input_ids)
            for r in recs]
    n_over = sum(L > args.max_in for L in plen)
    print(f"[qa-evidence] evaluating {tag} with evidence on {len(recs)} questions; prompt tokens max "
          f"{max(plen)}, {n_over} over --max-in {args.max_in}", file=sys.stderr)
    res, detail = evaluate_records(model, tok, recs, batch_size=args.batch_size,
                                   causal_user=RAW_CAUSAL_USER, max_new_tokens=args.max_new_tokens,
                                   max_in=args.max_in)
    for d, r, L in zip(detail, recs, plen):
        gold = {norm(a) for a in r["answers"]}
        d["evidence_path"] = r["evidence_path"]
        d["n_evidence"] = len(r["evidence_cands"])
        d["gold_in_evidence"] = bool(gold & {norm(x) for x in r["evidence_cands"]})
        d["prompt_tokens"] = L
    meta = {"run": args.run, "base_model": args.model, "cap": args.cap, "n_per_hop": args.n_per_hop,
            "eval_seed": 0, "max_new_tokens": args.max_new_tokens, "max_in": args.max_in,
            "prompt_tokens_max": max(plen), "prompts_over_max_in": n_over, "prompt_template": EV_USER,
            "evidence_stats": evidence_stats(recs, "evidence_cands", "answers")}
    _write((Path(args.out_root) if args.out_root else OUT_ROOT) / tag, tag, res, detail, meta)


def reference(args) -> None:
    """No-learning references on the same evidence: copy the first reached entity / all of them."""
    config.ensure_dirs()
    ret = Retriever(args.cap)
    recs = _ev_records(ret, args.n_per_hop)
    for name, pick in (("first", lambda c: c[:1]), ("all", lambda c: c)):
        detail, agg = [], {}
        for r in recs:
            s = score_one(" | ".join(pick(r["evidence_cands"])), r["answers"])
            detail.append({"qid": r["qid"], "hop": r["hop"], "n_answers": len(r["answers"]), **s})
        hops = sorted({d["hop"] for d in detail})
        keys = [k for k in detail[0] if k not in ("qid", "hop", "n_answers")]
        def avg(rows):
            return {**{k: sum(d[k] for d in rows) / len(rows) for k in keys}, "n": len(rows)}
        res = {"overall": avg(detail), "by_hop": {h: avg([d for d in detail if d["hop"] == h]) for h in hops}}
        meta = {"reference": f"copy {name} reached entity/entities", "cap": args.cap,
                "evidence_stats": evidence_stats(recs, "evidence_cands", "answers")}
        _write((Path(args.out_root) if args.out_root else OUT_ROOT) / f"reference_{name}_cap{args.cap}",
               f"reference_{name}_cap{args.cap}", res, detail, meta)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--policy", default="random")
    b.add_argument("--mode", choices=["evidence", "mix", "corrupt"], required=True)
    b.add_argument("--mix-rate", type=float, default=0.5)
    b.add_argument("--seed", type=int, default=0, help="mix assignment / donor draw seed")
    b.add_argument("--cap", type=int, default=20)
    b.add_argument("--match-count", action="store_true",
                   help="corrupt mode: donor must also show the same number of entities (bank tag qaevbad2)")
    e = sub.add_parser("eval")
    e.add_argument("--run", default=None, help="adapter dir (omit for zero-shot base)")
    e.add_argument("--model", default=config.SMALL_MODEL)
    e.add_argument("--cap", type=int, default=20)
    e.add_argument("--n-per-hop", type=int, default=600)
    e.add_argument("--batch-size", type=int, default=32)
    e.add_argument("--max-new-tokens", type=int, default=24)
    e.add_argument("--max-in", type=int, default=320,
                   help="prompt token budget (closed-book runs use 160; evidence prompts need up to ~210)")
    e.add_argument("--load-4bit", action="store_true")
    e.add_argument("--tag", default=None)
    e.add_argument("--out-root", default=None)
    r = sub.add_parser("reference")
    r.add_argument("--cap", type=int, default=20)
    r.add_argument("--n-per-hop", type=int, default=600)
    r.add_argument("--out-root", default=None)
    args = ap.parse_args()
    {"build": build, "eval": eval_run, "reference": reference}[args.cmd](args)


if __name__ == "__main__":
    main()
