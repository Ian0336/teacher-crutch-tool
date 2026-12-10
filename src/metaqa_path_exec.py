"""MetaQA path-executor and verifier-data pipeline.

This is intentionally separate from the closed-book SFT runner. It tests the
grounded alternative suggested by the audit:

    question -> relation-path signature -> KG execution -> candidate set
    optional: (question, path, candidate) -> yes/no verifier

The default path predictor is a MetaQA template index learned from train/aligned
paths. It uses gold paths only to learn the template-to-path mapping; evaluation
uses only the test question's template and topic entity, then executes in the KG.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import config
from eval_metaqa import (METRIC_KEYS, RAW_CAUSAL_USER, RAW_SEQ2SEQ_TEMPLATE,
                         generate, get_device, is_seq2seq_model,
                         load_model_tokenizer, norm, sample_eval_set, score_one)
from load_metaqa import load_graph, load_name_index, load_qa

TEMPLATE_RE = re.compile(r"\[.+?\]")
STEP_SEP = " / "


def link(name_index: dict[str, list[str]], surface: str) -> list[str]:
    return name_index.get(str(surface).strip().lower(), [])


def question_template(rec: dict) -> str:
    raw = rec.get("question_raw") or rec.get("question", "")
    return TEMPLATE_RE.sub("[E]", raw).strip().lower()


def step_to_str(kind: str, rev: bool) -> str:
    return f"{kind}{'<-' if rev else '->'}"


def str_to_step(text: str) -> tuple[str, bool]:
    text = text.strip()
    if text.endswith("->"):
        return text[:-2], False
    if text.endswith("<-"):
        return text[:-2], True
    raise ValueError(f"bad path step: {text!r}")


def sig_to_str(sig: tuple[tuple[str, bool], ...]) -> str:
    return STEP_SEP.join(step_to_str(k, r) for k, r in sig)


def str_to_sig(text: str) -> tuple[tuple[str, bool], ...]:
    return tuple(str_to_step(p) for p in text.split(STEP_SEP) if p.strip())


def signature_from_path(path: list) -> tuple[tuple[str, bool], ...]:
    return tuple((str(tr[1]), bool(tr[2])) for tr in path)


def load_train_index() -> dict[str, dict]:
    return {r["qid"]: r for r in load_qa("train")}


def load_template_paths(*, max_paths_per_template: int = 8) -> dict[str, list[tuple[tuple[str, bool], ...]]]:
    """Return template -> ranked path signatures learned from aligned train pool."""
    train_by_qid = load_train_index()
    path_counts: dict[str, Counter] = defaultdict(Counter)
    aligned_path = config.ALIGN_DIR / "aligned_train.jsonl"
    if not aligned_path.exists():
        raise FileNotFoundError(f"{aligned_path} missing; run src/align.py first")

    n_rows = n_paths = 0
    with open(aligned_path, encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            src = train_by_qid.get(a["qid"], a)
            tmpl = question_template(src)
            n_rows += 1
            for path in a.get("sample_paths") or []:
                sig = signature_from_path(path)
                if not sig:
                    continue
                path_counts[tmpl][sig] += 1
                n_paths += 1
    ranked = {
        tmpl: [sig for sig, _ in counts.most_common(max_paths_per_template)]
        for tmpl, counts in path_counts.items()
    }
    print(f"[path-index] templates={len(ranked)} aligned_rows={n_rows} paths={n_paths}",
          file=sys.stderr)
    return ranked


def execute_signature(g, start_nodes: list[str], sig: tuple[tuple[str, bool], ...],
                      *, max_nodes_per_step: int = 5000) -> tuple[list[str], bool]:
    """Execute a relation/reversal signature over outgoing KG edges."""
    frontier = [n for n in start_nodes if n in g]
    truncated = False
    for kind, rev in sig:
        nxt, seen = [], set()
        for node in frontier:
            for _, nbr, attrs in g.out_edges(node, data=True):
                if attrs.get("kind") != kind or bool(attrs.get("rev", False)) != rev:
                    continue
                if nbr in seen:
                    continue
                seen.add(nbr)
                nxt.append(nbr)
                if len(nxt) >= max_nodes_per_step:
                    truncated = True
                    break
            if truncated:
                break
        frontier = nxt
        if not frontier:
            break
    return frontier, truncated


def topic_nodes_for(rec: dict, name_index: dict[str, list[str]]) -> list[str]:
    return link(name_index, rec.get("topic_entity", ""))


def candidate_items(g, name_index, rec: dict, sigs: list[tuple[tuple[str, bool], ...]],
                    *, candidate_cap_per_path: int = 128,
                    max_nodes_per_step: int = 5000) -> tuple[list[dict], bool]:
    starts = topic_nodes_for(rec, name_index)
    items, seen = [], set()
    any_trunc = False
    for rank, sig in enumerate(sigs):
        cands, trunc = execute_signature(
            g, starts, sig, max_nodes_per_step=max_nodes_per_step)
        any_trunc = any_trunc or trunc
        for cand in cands[:candidate_cap_per_path]:
            key = norm(cand)
            if key in seen:
                continue
            seen.add(key)
            items.append({"candidate": cand, "path_rank": rank,
                          "path_signature": sig_to_str(sig)})
    return items, any_trunc


def verifier_prompt(question: str, path_signature: str, candidate: str,
                    evidence: bool = True) -> str:
    """Per-candidate yes/no verifier prompt.

    evidence=True  -> grounded: show the KG relation path that reached the
                      candidate (open-book verification).
    evidence=False -> closed-book: only (question, candidate); the model must
                      judge from parametric memory, with no path crutch.
    """
    if evidence:
        return (
            "Decide whether the candidate is a correct answer to the MetaQA movie question "
            "under the proposed KG relation path. Answer only yes or no.\n"
            f"Question: {question}\n"
            f"Proposed path: {path_signature}\n"
            f"Candidate answer: {candidate}\n"
            "Correct?"
        )
    return (
        "Decide whether the candidate is a correct answer to the MetaQA movie question. "
        "Answer only yes or no.\n"
        f"Question: {question}\n"
        f"Candidate answer: {candidate}\n"
        "Correct?"
    )


def _causal_prompt_content(tok, content: str) -> str:
    msgs = [{"role": "user", "content": content}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _first_token_ids(tok, texts: list[str]) -> list[int]:
    ids = []
    for text in texts:
        enc = tok(text, add_special_tokens=False).input_ids
        if enc:
            ids.append(enc[0])
    return sorted(set(ids))


def score_yes_no_logits(model, tok, prompts: list[str], *, batch_size: int = 32) -> list[float]:
    """Return log P(yes*) - log P(no*) from the first generated token.

    The verifier is trained to answer exactly "yes" or "no". Scoring the first
    answer token avoids brittle text decoding and lets us sweep thresholds.
    """
    if is_seq2seq_model(model):
        raise NotImplementedError("logit verifier scoring is implemented for causal models")
    import torch

    device = get_device()
    yes_ids = _first_token_ids(tok, ["yes", "Yes", "YES", " yes", " Yes", "\nyes", "\nYes"])
    no_ids = _first_token_ids(tok, ["no", "No", "NO", " no", " No", "\nno", "\nNo"])
    if not yes_ids or not no_ids:
        raise RuntimeError("could not tokenize yes/no labels")

    formatted = [_causal_prompt_content(tok, RAW_CAUSAL_USER.format(q=p)) for p in prompts]
    out: list[float] = []
    for i in range(0, len(formatted), batch_size):
        batch = formatted[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=256, add_special_tokens=False).to(device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :]
            yes = torch.logsumexp(logits[:, yes_ids], dim=-1)
            no = torch.logsumexp(logits[:, no_ids], dim=-1)
            out.extend((yes - no).float().cpu().tolist())
    return out


def _fallback_rate(rows: list[dict]) -> float:
    """Fraction of questions whose prediction came from --verifier-fallback
    (nothing accepted by the verifier). Logged since 2026-10-25."""
    return (sum(1 for r in rows if r.get("fallback_fired")) / len(rows)) if rows else 0.0


def mask_draw(mask_seed: int, qid: str, path: str, rate: float) -> bool:
    """Deterministic Bernoulli(rate) draw for the evidence-masking control (2026-10-26).

    Keyed on (seed, question, distinct path) and independent of iteration order, so
    the same mask can be re-derived offline from a saved candidate dump: every
    candidate of a question that was reached by the same path is masked together
    (the path is hidden from the verifier prompt, the candidate itself is kept).
    """
    h = hashlib.sha256(f"{mask_seed}|{qid}|{path}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64 < rate


def _mask_summary(detail: list[dict]) -> dict:
    """Realised masking rates (what was actually hidden, not the nominal rate)."""
    n_c = sum(r["n_candidates"] for r in detail)
    n_m = sum(r.get("n_masked") or 0 for r in detail)
    by_hop: dict = defaultdict(lambda: [0, 0])
    for r in detail:
        by_hop[r["hop"]][0] += r.get("n_masked") or 0
        by_hop[r["hop"]][1] += r["n_candidates"]
    return {
        "masked_candidates": n_m,
        "masked_candidate_fraction": (n_m / n_c) if n_c else 0.0,
        "masked_candidate_fraction_by_hop": {h: (m / c if c else 0.0)
                                             for h, (m, c) in sorted(by_hop.items())},
        "questions_any_masked": sum(1 for r in detail if (r.get("n_masked") or 0) > 0),
        "questions_all_masked": sum(1 for r in detail
                                    if r["n_candidates"] and r.get("n_masked") == r["n_candidates"]),
    }


def _average_metrics(rows: list[dict]) -> dict:
    by_hop = defaultdict(lambda: {**{k: 0.0 for k in METRIC_KEYS}, "n": 0})
    tot = {**{k: 0.0 for k in METRIC_KEYS}, "n": 0}
    for r in rows:
        h = r["hop"]
        for k in METRIC_KEYS:
            by_hop[h][k] += r[k]
            tot[k] += r[k]
        by_hop[h]["n"] += 1
        tot["n"] += 1

    def avg(d: dict) -> dict:
        return {**{k: d[k] / d["n"] for k in METRIC_KEYS}, "n": d["n"]}

    return {"overall": avg(tot),
            "by_hop": {h: avg(by_hop[h]) for h in sorted(by_hop)}}


def evaluate_path_executor(args) -> None:
    config.ensure_dirs()
    g = load_graph()
    name_index = load_name_index()
    path_index = load_template_paths(max_paths_per_template=max(args.top_k_paths, 8))
    records = sample_eval_set(args.n_per_hop, seed=args.seed)

    per_rec: list[dict] = []
    missing_template = no_candidates = truncated = 0
    for i, rec in enumerate(records):
        tmpl = question_template(rec)
        sigs = path_index.get(tmpl, [])[:args.top_k_paths]
        if not sigs:
            missing_template += 1
        items, trunc = candidate_items(
            g, name_index, rec, sigs,
            candidate_cap_per_path=args.candidate_cap_per_path,
            max_nodes_per_step=args.max_nodes_per_step,
        )
        truncated += bool(trunc)
        if not items:
            no_candidates += 1
        per_rec.append({"rec": rec, "items": items, "template": tmpl,
                        "path_signatures": [sig_to_str(s) for s in sigs]})

    # Evidence shown to the verifier. "shuffled" (control, added 2026-10-26): every
    # candidate of a question is shown the top path of a DIFFERENT question of the same
    # hop whose top path differs, i.e. evidence of the right shape but the wrong content.
    shuffled_sig: dict[int, str] = {}
    if args.eval_evidence == "shuffled":
        rng_sh = random.Random(args.shuffle_seed)
        by_hop: dict[int, list[int]] = defaultdict(list)
        for i, row in enumerate(per_rec):
            if row["path_signatures"]:
                by_hop[int(row["rec"]["hop"])].append(i)
        for idxs in by_hop.values():
            for i in idxs:
                own = per_rec[i]["path_signatures"][0]
                pool = [j for j in idxs if j != i and per_rec[j]["path_signatures"][0] != own]
                shuffled_sig[i] = (per_rec[rng_sh.choice(pool)]["path_signatures"][0]
                                   if pool else own)

    # "masked" (control, added 2026-10-26): a fixed fraction of each question's distinct
    # paths is hidden from the verifier (those candidates get the closed-book prompt, all
    # other candidates the grounded prompt). Candidates and gold are unchanged.
    mask_rate = float(getattr(args, "mask_rate", 0.0) or 0.0)
    mask_seed = int(getattr(args, "mask_seed", 0) or 0)
    masked: set[tuple[int, int]] = set()
    if args.eval_evidence == "masked":
        for i, row in enumerate(per_rec):
            for j, item in enumerate(row["items"]):
                if mask_draw(mask_seed, str(row["rec"]["qid"]), item["path_signature"], mask_rate):
                    masked.add((i, j))

    prompts, prompt_keys = [], []
    evidence_shown: dict[tuple[int, int], str | None] = {}
    if args.verifier_run:
        for i, row in enumerate(per_rec):
            for j, item in enumerate(row["items"]):
                sig = (shuffled_sig.get(i, item["path_signature"])
                       if args.eval_evidence == "shuffled" else item["path_signature"])
                show = args.eval_evidence != "none" and (i, j) not in masked
                evidence_shown[(i, j)] = sig if show else None
                prompts.append(verifier_prompt(
                    row["rec"]["question"], sig, item["candidate"], evidence=show))
                prompt_keys.append((i, j))

    pred_by_item: dict[tuple[int, int], str] = {}
    score_by_item: dict[tuple[int, int], float] = {}
    if args.verifier_run:
        print(f"[verifier] scoring {len(prompts)} candidates with {args.verifier_run}",
              file=sys.stderr)
        model, tok = load_model_tokenizer(
            args.verifier_run, base_for_adapter=args.model,
            load_4bit=args.load_4bit)
        if args.verifier_mode == "logit":
            scores = score_yes_no_logits(model, tok, prompts, batch_size=args.batch_size)
            score_by_item = {k: s for k, s in zip(prompt_keys, scores)}
        else:
            outs = generate(
                model, tok, prompts, batch_size=args.batch_size,
                max_new_tokens=4, causal_user=RAW_CAUSAL_USER,
                seq2seq_tmpl=RAW_SEQ2SEQ_TEMPLATE)
            pred_by_item = {k: o for k, o in zip(prompt_keys, outs)}

    def build_detail(threshold: float | None = None) -> list[dict]:
        detail = []
        for i, row in enumerate(per_rec):
            rec = row["rec"]
            items = row["items"]
            use_verifier = bool(args.verifier_run)
            force_top1 = args.hybrid_hop_min is not None and int(rec["hop"]) < args.hybrid_hop_min
            if force_top1:
                use_verifier = False

            n_accepted = None
            fallback_fired = False
            max_verifier_score = None
            if use_verifier:
                kept = []
                for j, item in enumerate(items):
                    item = dict(item)
                    if args.verifier_mode == "logit":
                        score = score_by_item.get((i, j), float("-inf"))
                        item["verifier_score"] = score
                        if math.isfinite(score) and (
                                max_verifier_score is None or score > max_verifier_score):
                            max_verifier_score = score
                        if score >= (args.score_threshold if threshold is None else threshold):
                            kept.append(item)
                    else:
                        out = pred_by_item.get((i, j), "")
                        item["verifier_pred"] = out
                        if norm(out).startswith("yes"):
                            kept.append(item)
                # Record whether the fallback, not the verifier, produced the
                # prediction (logging only; selection behaviour is unchanged).
                n_accepted = len(kept)
                if not kept:
                    if args.verifier_fallback == "top1":
                        kept = [dict(it) for it in items if it["path_rank"] == 0]
                    elif args.verifier_fallback == "all":
                        kept = [dict(it) for it in items]
                    fallback_fired = bool(kept)
                items_out = kept
            else:
                # Unfiltered executor baseline keeps the requested top-k union.
                # Hybrid lower-hop branch explicitly routes to top-1.
                if force_top1:
                    items_out = [dict(it) for it in items if it["path_rank"] == 0]
                else:
                    items_out = [dict(it) for it in items]

            pred_list = [it["candidate"] for it in items_out]
            pred = " | ".join(pred_list[:args.max_pred_answers])
            scores = score_one(pred, rec["answers"])
            gold_norm = {norm(a) for a in rec["answers"]}
            detail.append({
                "qid": rec["qid"],
                "hop": rec["hop"],
                "n_answers": len(rec["answers"]),
                "template": row["template"],
                "path_signatures": row["path_signatures"],
                "evidence_signature": (shuffled_sig.get(i)
                                       if args.eval_evidence == "shuffled" else None),
                "n_candidates": len(items),
                "n_masked": (sum(1 for j in range(len(items)) if (i, j) in masked)
                             if args.eval_evidence == "masked" else None),
                "n_pred": len(pred_list[:args.max_pred_answers]),
                "n_accepted": n_accepted,
                "fallback_fired": fallback_fired,
                "max_verifier_score": max_verifier_score,
                "pred": pred,
                "gold": rec["answers"][:8],
                "candidate_preview": [
                    {**it, "gold": norm(it["candidate"]) in gold_norm,
                     **({"verifier_score": score_by_item[(i, j)]}
                        if (i, j) in score_by_item else {}),
                     **({"masked": (i, j) in masked}
                        if args.eval_evidence == "masked" else {})}
                    for j, it in enumerate(items[:20])
                ],
                **scores,
            })
        return detail

    detail = build_detail()

    def write_score_dump(out_dir: Path) -> None:
        """Full per-candidate verifier scores (candidate_preview keeps only the first 20).
        One line per question; gold is the complete answer list. Added 2026-10-26 so that
        evidence-missingness variants can be composed offline from the saved scores."""
        with open(out_dir / "candidate_scores.jsonl", "w", encoding="utf-8") as f:
            for i, row in enumerate(per_rec):
                rec = row["rec"]
                f.write(json.dumps({
                    "qid": rec["qid"], "hop": rec["hop"], "gold": rec["answers"],
                    "eval_evidence": args.eval_evidence,
                    "path_signatures": row["path_signatures"],
                    "candidates": [
                        {"candidate": it["candidate"], "path_rank": it["path_rank"],
                         "path_signature": it["path_signature"],
                         "evidence": evidence_shown.get((i, j)),
                         "masked": (i, j) in masked,
                         "score": score_by_item.get((i, j))}
                        for j, it in enumerate(row["items"])],
                }, ensure_ascii=False) + "\n")

    metrics = _average_metrics(detail)
    run_name = args.run_name or (
        f"template_top{args.top_k_paths}"
        f"{'_verifier' if args.verifier_run else ''}"
        f"_n{args.n_per_hop}"
    )
    out_dir = config.EXECUTOR_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_name": run_name,
        "top_k_paths": args.top_k_paths,
        "n_per_hop": args.n_per_hop,
        "candidate_cap_per_path": args.candidate_cap_per_path,
        "max_pred_answers": args.max_pred_answers,
        "verifier_run": args.verifier_run,
        "base_model": args.model,
        "verifier_mode": args.verifier_mode,
        "verifier_fallback": args.verifier_fallback,
        "eval_evidence": args.eval_evidence,
        "shuffle_seed": args.shuffle_seed if args.eval_evidence == "shuffled" else None,
        "mask_rate": mask_rate if args.eval_evidence == "masked" else None,
        "mask_seed": mask_seed if args.eval_evidence == "masked" else None,
        "mask_unit": ("question x distinct path (sha256 draw, see mask_draw)"
                      if args.eval_evidence == "masked" else None),
        **(_mask_summary(detail) if args.eval_evidence == "masked" else {}),
        "score_threshold": args.score_threshold,
        "hybrid_hop_min": args.hybrid_hop_min,
        "missing_template": missing_template,
        "no_candidates": no_candidates,
        "truncated_records": truncated,
        "fallback_fired": sum(1 for r in detail if r.get("fallback_fired")),
        "fallback_rate": _fallback_rate(detail),
        "dump_scores": bool(args.dump_scores),
    }
    (out_dir / "eval.json").write_text(
        json.dumps({"tag": run_name, "metrics": metrics, "meta": meta}, indent=2),
        encoding="utf-8")
    (out_dir / "eval_detail.json").write_text(
        json.dumps(detail, ensure_ascii=False), encoding="utf-8")
    if args.dump_scores and args.verifier_run and args.verifier_mode == "logit":
        write_score_dump(out_dir)
    if args.sweep_thresholds:
        sweep = []
        for threshold in [float(x) for x in args.sweep_thresholds.split(",") if x.strip()]:
            rows = build_detail(threshold)
            sweep.append({"threshold": threshold, "metrics": _average_metrics(rows),
                          "fallback_rate": _fallback_rate(rows)})
        (out_dir / "threshold_sweep.json").write_text(
            json.dumps(sweep, indent=2), encoding="utf-8")
    print(f"[executor] wrote {out_dir}")
    print(json.dumps({"metrics": metrics, "meta": meta}, indent=2))


def template_answer_pools() -> dict[str, list[str]]:
    pools: dict[str, Counter] = defaultdict(Counter)
    for rec in load_qa("train"):
        tmpl = question_template(rec)
        for ans in rec["answers"]:
            pools[tmpl][ans] += 1
    return {t: [a for a, _ in c.most_common()] for t, c in pools.items()}


def build_verifier_data(args) -> None:
    config.ensure_dirs()
    rng = random.Random(args.seed)
    g = load_graph()
    name_index = load_name_index()
    train_by_qid = load_train_index()
    path_index = load_template_paths(max_paths_per_template=max(args.top_k_paths, 8))
    answer_pools = template_answer_pools()

    src = config.SELECTION_DIR / f"{args.policy}.jsonl"
    if not src.exists():
        raise FileNotFoundError(f"{src} missing")
    base_rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    ev_tag = {"path": "", "none": "_noev"}[args.evidence]
    out = config.SELECTION_DIR / f"{args.policy}_pathverifier{ev_tag}.jsonl"

    rows_out = []
    stats = Counter()
    for r in base_rows:
        full = train_by_qid.get(r["qid"], r)
        full = {**full, "question": r.get("question", full.get("question", "")),
                "answers": r.get("answers", full.get("answers", []))}
        tmpl = question_template(full)
        sigs = path_index.get(tmpl, [])[:args.top_k_paths]
        items, _ = candidate_items(
            g, name_index, full, sigs,
            candidate_cap_per_path=args.candidate_cap_per_path,
            max_nodes_per_step=args.max_nodes_per_step,
        )
        gold_norm = {norm(a) for a in full.get("answers", [])}
        pos = [it for it in items if norm(it["candidate"]) in gold_norm]
        neg = [it for it in items if norm(it["candidate"]) not in gold_norm]

        # Ensure positive supervision even when the top-k executor cap missed a
        # gold member. At inference the verifier still only filters executor
        # candidates; this just stabilizes the yes/no task.
        if sigs:
            seen_pos = {norm(it["candidate"]) for it in pos}
            for ans in full.get("answers", []):
                if norm(ans) not in seen_pos:
                    pos.append({"candidate": ans, "path_rank": 0,
                                "path_signature": sig_to_str(sigs[0])})
                    seen_pos.add(norm(ans))

        if len(neg) < args.neg_per_q:
            seen = {norm(it["candidate"]) for it in pos + neg}
            for cand in answer_pools.get(tmpl, []):
                if norm(cand) in gold_norm or norm(cand) in seen:
                    continue
                neg.append({"candidate": cand, "path_rank": args.top_k_paths,
                            "path_signature": sig_to_str(sigs[0]) if sigs else ""})
                seen.add(norm(cand))
                if len(neg) >= args.neg_per_q:
                    break

        rng.shuffle(pos)
        rng.shuffle(neg)
        selected = [(it, "yes") for it in pos[:args.pos_per_q]]
        selected += [(it, "no") for it in neg[:args.neg_per_q]]
        rng.shuffle(selected)
        stats["source_questions"] += 1
        stats["questions_with_rows"] += bool(selected)
        stats["yes_rows"] += sum(1 for _, y in selected if y == "yes")
        stats["no_rows"] += sum(1 for _, y in selected if y == "no")
        for k, (it, label) in enumerate(selected):
            prompt = verifier_prompt(
                full["question"], it.get("path_signature", ""), it["candidate"],
                evidence=(args.evidence == "path"))
            rows_out.append({
                "qid": f"{r['qid']}#pv{k}",
                "hop": full.get("hop"),
                "question": prompt,
                "answers": [label],
                "candidate": it["candidate"],
                "path_signature": it.get("path_signature", ""),
                "path_rank": it.get("path_rank"),
                "label": label,
            })

    with open(out, "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {**stats, "rows": len(rows_out), "policy": args.policy,
            "evidence": args.evidence,
            "top_k_paths": args.top_k_paths,
            "candidate_cap_per_path": args.candidate_cap_per_path,
            "pos_per_q": args.pos_per_q, "neg_per_q": args.neg_per_q}
    meta_path = out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[pathverifier-data] wrote {out} ({len(rows_out)} rows)")
    print(json.dumps(meta, indent=2))
    print("\n=== sample verifier rows ===")
    for r in rows_out[:4]:
        print(f"- {r['question'].replace(chr(10), ' ')[:260]} -> {r['answers'][0]}")


def dump_path_index(args) -> None:
    config.ensure_dirs()
    path_index = load_template_paths(max_paths_per_template=args.top_k_paths)
    out = config.EXECUTOR_DIR / "metaqa_template_paths.json"
    serial = {t: [sig_to_str(s) for s in sigs[:args.top_k_paths]]
              for t, sigs in sorted(path_index.items())}
    out.write_text(json.dumps(serial, indent=2), encoding="utf-8")
    print(f"[path-index] wrote {out} ({len(serial)} templates)")


def hybrid_from_details(args) -> None:
    base = {r["qid"]: r for r in json.loads(Path(args.base_detail).read_text())}
    override = {r["qid"]: r for r in json.loads(Path(args.override_detail).read_text())}
    rows = []
    for qid in sorted(base):
        r = override[qid] if int(base[qid]["hop"]) >= args.override_hop_min else base[qid]
        rows.append(dict(r))
    metrics = _average_metrics(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "base_detail": args.base_detail,
        "override_detail": args.override_detail,
        "override_hop_min": args.override_hop_min,
        "n": len(rows),
    }
    (out_dir / "eval.json").write_text(
        json.dumps({"tag": out_dir.name, "metrics": metrics, "meta": meta}, indent=2),
        encoding="utf-8")
    (out_dir / "eval_detail.json").write_text(
        json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"[hybrid] wrote {out_dir}")
    print(json.dumps({"metrics": metrics, "meta": meta}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval", help="evaluate template path executor")
    p_eval.add_argument("--n-per-hop", type=int, default=600)
    p_eval.add_argument("--seed", type=int, default=0)
    p_eval.add_argument("--top-k-paths", type=int, default=1)
    p_eval.add_argument("--candidate-cap-per-path", type=int, default=128)
    p_eval.add_argument("--max-nodes-per-step", type=int, default=5000)
    p_eval.add_argument("--max-pred-answers", type=int, default=128)
    p_eval.add_argument("--run-name", default=None)
    p_eval.add_argument("--verifier-run", default=None,
                        help="LoRA adapter trained on *_pathverifier rows")
    p_eval.add_argument("--verifier-mode", choices=["generate", "logit"], default="generate",
                        help="generate = decode yes/no; logit = score first-token yes vs no")
    p_eval.add_argument("--score-threshold", type=float, default=0.0,
                        help="for --verifier-mode logit: keep candidates with yes-no score >= threshold")
    p_eval.add_argument("--sweep-thresholds", default="",
                        help="comma-separated logit thresholds; writes threshold_sweep.json")
    p_eval.add_argument("--hybrid-hop-min", type=int, default=None,
                        help="use top-1 deterministic executor below this hop; verifier at/above it")
    p_eval.add_argument("--model", default=config.SMALL_MODEL,
                        help="base model for --verifier-run")
    p_eval.add_argument("--batch-size", type=int, default=32)
    p_eval.add_argument("--load-4bit", action="store_true")
    p_eval.add_argument("--verifier-fallback", choices=["top1", "all", "none"],
                        default="top1")
    p_eval.add_argument("--eval-evidence", choices=["path", "none", "shuffled", "masked"],
                        default="path",
                        help="path = show the KG relation path to the verifier (grounded); "
                             "none = closed-book verification (question + candidate only); "
                             "shuffled = control: show the top path of another same-hop "
                             "question (right shape, wrong content); "
                             "masked = control: hide a --mask-rate fraction of each question's "
                             "distinct paths (those candidates get the closed-book prompt)")
    p_eval.add_argument("--shuffle-seed", type=int, default=0,
                        help="RNG seed for --eval-evidence shuffled")
    p_eval.add_argument("--mask-rate", type=float, default=0.3,
                        help="for --eval-evidence masked: Bernoulli rate per (question, path)")
    p_eval.add_argument("--mask-seed", type=int, default=0,
                        help="for --eval-evidence masked: seed of the deterministic mask draw")
    p_eval.add_argument("--dump-scores", action="store_true",
                        help="write candidate_scores.jsonl with every candidate's verifier "
                             "score (logit mode), not just the first 20 of candidate_preview")

    p_data = sub.add_parser("build-verifier-data",
                            help="write results/selection_runs/<policy>_pathverifier.jsonl")
    p_data.add_argument("--policy", default="random")
    p_data.add_argument("--top-k-paths", type=int, default=3)
    p_data.add_argument("--candidate-cap-per-path", type=int, default=64)
    p_data.add_argument("--max-nodes-per-step", type=int, default=5000)
    p_data.add_argument("--pos-per-q", type=int, default=4)
    p_data.add_argument("--neg-per-q", type=int, default=8)
    p_data.add_argument("--seed", type=int, default=0)
    p_data.add_argument("--evidence", choices=["path", "none"], default="path",
                        help="path = include KG relation path in the prompt (grounded); "
                             "none = closed-book verifier data (question + candidate only)")

    p_dump = sub.add_parser("dump-index", help="dump learned template path map")
    p_dump.add_argument("--top-k-paths", type=int, default=5)

    p_hyb = sub.add_parser("hybrid-from-details",
                           help="compose a router result from existing eval_detail files")
    p_hyb.add_argument("--base-detail", required=True,
                       help="detail file for lower hops, e.g. top-1 executor")
    p_hyb.add_argument("--override-detail", required=True,
                       help="detail file for high hops, e.g. verifier-filtered top-3")
    p_hyb.add_argument("--override-hop-min", type=int, default=3)
    p_hyb.add_argument("--out-dir", required=True)

    args = ap.parse_args()
    if args.cmd == "eval":
        evaluate_path_executor(args)
    elif args.cmd == "build-verifier-data":
        build_verifier_data(args)
    elif args.cmd == "dump-index":
        dump_path_index(args)
    elif args.cmd == "hybrid-from-details":
        hybrid_from_details(args)


if __name__ == "__main__":
    main()
