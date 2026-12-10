"""WebQSP executor feasibility probe and verifier-data builder.

Unlike MetaQA, WebQSP does not expose a tiny fixed template language. This script
therefore starts with a grounded feasibility question: do the NSM/GraftNet local
topic subgraphs contain named gold answers within a small hop radius, and how
large are the candidate sets?

It can also build a yes/no verifier dataset over local-subgraph candidates:

    Question + candidate path + candidate answer -> yes/no
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import config
from eval_metaqa import (METRIC_KEYS, RAW_CAUSAL_USER, RAW_SEQ2SEQ_TEMPLATE,
                         generate, load_model_tokenizer, norm, score_one)
from metaqa_path_exec import _mask_summary, mask_draw, score_yes_no_logits
from webqsp_load import ncard_bucket

_REL_BLACKLIST = ("freebase.", "common.", "type.", "user.", "kg.", "dataworld.",
                  "base.descriptive_names.", "base.schemastaging.")


def _junk(rel: str) -> bool:
    return any(part.startswith(_REL_BLACKLIST) for part in rel.split("/"))


def seg(rel: str) -> str:
    return rel.split(".")[-1].replace("_", " ").strip()


def load_webqsp_maps() -> tuple[list[str], list[str], dict[str, str], dict[str, int]]:
    ents = [l.strip() for l in open(config.WEBQSP_DATA_DIR / "entities.txt", encoding="utf-8")]
    rels = [l.strip() for l in open(config.WEBQSP_DATA_DIR / "relations.txt", encoding="utf-8")]
    mid2name = {}
    with open(config.WEBQSP_DATA_DIR / "mid2name.tsv", encoding="utf-8") as f:
        for line in f:
            mid, _, name = line.rstrip("\n").partition("\t")
            if name:
                mid2name[mid] = name
    mid_to_gid = {mid: i for i, mid in enumerate(ents)}
    return ents, rels, mid2name, mid_to_gid


def gid_name(gid: int, ents: list[str], mid2name: dict[str, str]) -> str | None:
    if gid < 0 or gid >= len(ents):
        return None
    return mid2name.get(ents[gid])


def load_raw_split(split: str) -> list[dict]:
    p = config.WEBQSP_DATA_DIR / f"{split}_simple.json"
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def adjacency(tuples: list, rels: list[str], *, undirected: bool, keep_junk: bool) -> dict[int, list[tuple[int, str]]]:
    adj: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for h, rr, t in tuples:
        rel = rels[rr] if rr < len(rels) else str(rr)
        if not keep_junk and _junk(rel):
            continue
        adj[h].append((t, f"{seg(rel)}->"))
        if undirected:
            adj[t].append((h, f"{seg(rel)}<-"))
    return adj


def reachable_candidates(rec: dict, ents: list[str], rels: list[str], mid2name: dict[str, str],
                         *, max_hops: int, undirected: bool, keep_junk: bool,
                         max_visits: int) -> dict[int, tuple[int, str]]:
    adj = adjacency(rec.get("subgraph", {}).get("tuples", []), rels,
                    undirected=undirected, keep_junk=keep_junk)
    starts = [g for g in rec.get("entities", []) if g in adj]
    out: dict[int, tuple[int, str]] = {}
    seen = set(starts)
    q = deque((s, 0, []) for s in starts)
    visits = 0
    while q and visits < max_visits:
        node, dist, path = q.popleft()
        visits += 1
        if dist >= max_hops:
            continue
        for nbr, step in adj.get(node, []):
            if nbr in seen:
                continue
            seen.add(nbr)
            npath = path + [step]
            name = gid_name(nbr, ents, mid2name)
            if name:
                out.setdefault(nbr, (dist + 1, " / ".join(npath)))
            q.append((nbr, dist + 1, npath))
    return out


def answer_texts(rec: dict) -> list[str]:
    return [a["text"] for a in rec.get("answers", []) if a.get("text")]


def probe(args) -> None:
    config.webqsp_ensure_dirs()
    ents, rels, mid2name, _ = load_webqsp_maps()
    rows = load_raw_split(args.split)
    detail = []
    path_hist = Counter()
    for rec in rows:
        answers = answer_texts(rec)
        if not answers:
            continue
        cands = reachable_candidates(
            rec, ents, rels, mid2name,
            max_hops=args.max_hops, undirected=args.undirected,
            keep_junk=args.keep_junk, max_visits=args.max_visits)
        names = []
        seen = set()
        for gid, (_, path) in sorted(cands.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0])):
            name = gid_name(gid, ents, mid2name)
            if not name or norm(name) in seen:
                continue
            seen.add(norm(name))
            names.append(name)
            path_hist[path] += 1
        pred = " | ".join(names[:args.max_pred_answers])
        scores = score_one(pred, answers)
        gold = {norm(a) for a in answers}
        cand = {norm(n) for n in names}
        detail.append({
            "qid": rec["id"],
            "hop": ncard_bucket(len(answers)),
            "n_answers": len(answers),
            "n_candidates": len(names),
            "answer_coverage": len(gold & cand) / len(gold) if gold else 0.0,
            "any_gold_reachable": bool(gold & cand),
            "gold": answers[:8],
            "pred": pred,
            **scores,
        })

    metrics = _avg(detail)
    meta = {
        "split": args.split,
        "max_hops": args.max_hops,
        "undirected": args.undirected,
        "keep_junk": args.keep_junk,
        "max_pred_answers": args.max_pred_answers,
        "mean_candidates": sum(r["n_candidates"] for r in detail) / max(1, len(detail)),
        "mean_answer_coverage": sum(r["answer_coverage"] for r in detail) / max(1, len(detail)),
        "any_gold_reachable": sum(r["any_gold_reachable"] for r in detail) / max(1, len(detail)),
        "top_paths": path_hist.most_common(20),
    }
    out_dir = config.WEBQSP_DATA_DIR / "executor_probe" / (
        f"{args.split}_h{args.max_hops}_{'undir' if args.undirected else 'dir'}"
        f"{'_junk' if args.keep_junk else ''}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(
        json.dumps({"tag": out_dir.name, "metrics": metrics, "meta": meta}, indent=2),
        encoding="utf-8")
    (out_dir / "eval_detail.json").write_text(json.dumps(detail, ensure_ascii=False),
                                               encoding="utf-8")
    print(f"[wq-exec-probe] wrote {out_dir}")
    print(json.dumps({"metrics": metrics, "meta": meta}, indent=2)[:6000])


def _avg(rows: list[dict]) -> dict:
    by = defaultdict(lambda: {**{k: 0.0 for k in METRIC_KEYS}, "coverage": 0.0, "n": 0})
    tot = {**{k: 0.0 for k in METRIC_KEYS}, "coverage": 0.0, "n": 0}
    for r in rows:
        h = r["hop"]
        for k in METRIC_KEYS:
            by[h][k] += r[k]
            tot[k] += r[k]
        by[h]["coverage"] += r["answer_coverage"]
        tot["coverage"] += r["answer_coverage"]
        by[h]["n"] += 1
        tot["n"] += 1

    def avg(d: dict) -> dict:
        return {**{k: d[k] / d["n"] for k in METRIC_KEYS},
                "answer_coverage": d["coverage"] / d["n"], "n": d["n"]}

    return {"overall": avg(tot), "by_ncard": {h: avg(by[h]) for h in sorted(by)}}


def verifier_prompt(question: str, path: str, candidate: str,
                    evidence: bool = True) -> str:
    """Per-candidate yes/no verifier prompt (WebQSP).

    evidence=True  -> grounded: show the local KG path that reached the candidate.
    evidence=False -> closed-book: only (question, candidate); no path crutch.
    """
    if evidence:
        return (
            "Decide whether the candidate is a correct answer to the WebQSP question "
            "using the local KG path evidence. Answer only yes or no.\n"
            f"Question: {question}\n"
            f"Candidate path: {path}\n"
            f"Candidate answer: {candidate}\n"
            "Correct?"
        )
    return (
        "Decide whether the candidate is a correct answer to the WebQSP question. "
        "Answer only yes or no.\n"
        f"Question: {question}\n"
        f"Candidate answer: {candidate}\n"
        "Correct?"
    )


def build_verifier_data(args) -> None:
    config.webqsp_ensure_dirs()
    rng = random.Random(args.seed)
    ents, rels, mid2name, mid_to_gid = load_webqsp_maps()
    raw = {r["id"]: r for r in load_raw_split("train")}
    subset = config.WEBQSP_SELECTION_DIR / f"{args.policy}.jsonl"
    rows = [json.loads(l) for l in open(subset, encoding="utf-8") if l.strip()]
    ev_tag = {"path": "", "none": "_noev"}[args.evidence]
    out = config.WEBQSP_SELECTION_DIR / f"{args.policy}_execverifier{ev_tag}.jsonl"

    out_rows = []
    stats = Counter()
    for row in rows:
        rec = raw.get(row["qid"])
        if not rec:
            continue
        answers = answer_texts(rec)
        gold = {norm(a) for a in answers}
        cands = reachable_candidates(
            rec, ents, rels, mid2name,
            max_hops=args.max_hops, undirected=args.undirected,
            keep_junk=args.keep_junk, max_visits=args.max_visits)
        named = []
        seen = set()
        for gid, (dist, path) in sorted(cands.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0])):
            name = gid_name(gid, ents, mid2name)
            if not name or norm(name) in seen:
                continue
            seen.add(norm(name))
            named.append({"candidate": name, "path": path, "dist": dist})
        pos = [c for c in named if norm(c["candidate"]) in gold]
        neg = [c for c in named if norm(c["candidate"]) not in gold]
        seen_pos = {norm(c["candidate"]) for c in pos}
        for ans in answers:
            if norm(ans) not in seen_pos:
                pos.append({"candidate": ans, "path": "gold answer annotation", "dist": 0})
                seen_pos.add(norm(ans))
                stats["annotation_only_pos"] += 1
        rng.shuffle(pos)
        rng.shuffle(neg)
        selected = [(c, "yes") for c in pos[:args.pos_per_q]]
        selected += [(c, "no") for c in neg[:args.neg_per_q]]
        rng.shuffle(selected)
        stats["source_questions"] += 1
        stats["questions_with_rows"] += bool(selected)
        stats["yes_rows"] += sum(1 for _, y in selected if y == "yes")
        stats["no_rows"] += sum(1 for _, y in selected if y == "no")
        for k, (cand, label) in enumerate(selected):
            out_rows.append({
                "qid": f"{row['qid']}#wev{k}",
                "question": verifier_prompt(rec["question"], cand["path"], cand["candidate"],
                                            evidence=(args.evidence == "path")),
                "answers": [label],
                "candidate": cand["candidate"],
                "candidate_path": cand["path"],
                "label": label,
                "ncard": ncard_bucket(len(answers)),
            })

    with open(out, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {**stats, "rows": len(out_rows), "policy": args.policy,
            "evidence": args.evidence,
            "max_hops": args.max_hops, "undirected": args.undirected,
            "keep_junk": args.keep_junk, "pos_per_q": args.pos_per_q,
            "neg_per_q": args.neg_per_q}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[wq-execverifier] wrote {out} ({len(out_rows)} rows)")
    print(json.dumps(meta, indent=2))
    for r in out_rows[:4]:
        print(f"- {r['question'].replace(chr(10), ' ')[:260]} -> {r['answers'][0]}")


def eval_verifier(args) -> None:
    config.webqsp_ensure_dirs()
    ents, rels, mid2name, _ = load_webqsp_maps()
    raw_rows = load_raw_split(args.split)
    per_rec = []
    for i, rec in enumerate(raw_rows):
        answers = answer_texts(rec)
        if not answers:
            continue
        cands = reachable_candidates(
            rec, ents, rels, mid2name,
            max_hops=args.max_hops, undirected=args.undirected,
            keep_junk=args.keep_junk, max_visits=args.max_visits)
        named = []
        seen = set()
        for gid, (dist, path) in sorted(cands.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0])):
            if len(named) >= args.candidate_cap:
                break
            name = gid_name(gid, ents, mid2name)
            if not name or norm(name) in seen:
                continue
            seen.add(norm(name))
            item = {"candidate": name, "path": path, "dist": dist}
            named.append(item)
        per_rec.append({"rec": rec, "answers": answers, "items": named})

    # Evidence shown to the verifier. "shuffled" (control, added 2026-10-26): all candidates
    # of a question are shown the first candidate's path of a DIFFERENT question whose path
    # differs, i.e. evidence of the right shape but the wrong content.
    shuffled_path: dict[int, str] = {}
    if args.eval_evidence == "shuffled":
        rng_sh = random.Random(args.shuffle_seed)
        idxs = [i for i, row in enumerate(per_rec) if row["items"]]
        for i in idxs:
            own = per_rec[i]["items"][0]["path"]
            pool = [j for j in idxs if j != i and per_rec[j]["items"][0]["path"] != own]
            shuffled_path[i] = (per_rec[rng_sh.choice(pool)]["items"][0]["path"]
                                if pool else own)

    # "shuffled_matched" (stricter control, added 2026-10-26): every distinct own path of a
    # question is replaced by a donor path of the SAME hop length (dist) taken from a
    # different question (donor != own path), so candidates sharing a path still share one.
    # Donors are drawn from the (question, distinct path) pairs of that length, i.e. with
    # the natural frequency of paths across questions.
    matched_path: dict[tuple[int, str], str] = {}
    if args.eval_evidence == "shuffled_matched":
        rng_sh = random.Random(args.shuffle_seed)
        pools: dict[int, list[tuple[int, str]]] = defaultdict(list)
        own_paths: list[list[tuple[str, int]]] = []
        for i, row in enumerate(per_rec):
            seen_p: dict[str, int] = {}
            for it in row["items"]:
                seen_p.setdefault(it["path"], int(it["dist"]))
            own_paths.append(list(seen_p.items()))
            for p, d in seen_p.items():
                pools[d].append((i, p))
        for i, plist in enumerate(own_paths):
            for p, d in plist:
                pool = [q for (j, q) in pools[d] if j != i and q != p]
                matched_path[(i, p)] = rng_sh.choice(pool) if pool else p

    # "masked" (control, added 2026-10-26): a fixed fraction of each question's distinct
    # paths is hidden (those candidates get the closed-book prompt); candidates unchanged.
    mask_rate = float(getattr(args, "mask_rate", 0.0) or 0.0)
    mask_seed = int(getattr(args, "mask_seed", 0) or 0)
    masked: set[tuple[int, int]] = set()
    if args.eval_evidence == "masked":
        for i, row in enumerate(per_rec):
            for j, item in enumerate(row["items"]):
                if mask_draw(mask_seed, str(row["rec"]["id"]), item["path"], mask_rate):
                    masked.add((i, j))

    prompts, keys = [], []
    evidence_shown: dict[tuple[int, int], str | None] = {}
    if args.verifier_run:
        for i, row in enumerate(per_rec):
            for j, item in enumerate(row["items"]):
                if args.eval_evidence == "shuffled":
                    path = shuffled_path.get(i, item["path"])
                elif args.eval_evidence == "shuffled_matched":
                    path = matched_path.get((i, item["path"]), item["path"])
                else:
                    path = item["path"]
                show = args.eval_evidence != "none" and (i, j) not in masked
                evidence_shown[(i, j)] = path if show else None
                prompts.append(verifier_prompt(row["rec"]["question"], path, item["candidate"],
                                               evidence=show))
                keys.append((i, j))

    pred_by_item: dict[tuple[int, int], str] = {}
    score_by_item: dict[tuple[int, int], float] = {}
    if args.verifier_run:
        model, tok = load_model_tokenizer(args.verifier_run, base_for_adapter=args.model,
                                          load_4bit=args.load_4bit)
        if args.verifier_mode == "logit":
            scores = score_yes_no_logits(model, tok, prompts, batch_size=args.batch_size)
            score_by_item = {k: s for k, s in zip(keys, scores)}
        else:
            outs = generate(model, tok, prompts, batch_size=args.batch_size,
                            max_new_tokens=4, causal_user=RAW_CAUSAL_USER,
                            seq2seq_tmpl=RAW_SEQ2SEQ_TEMPLATE)
            pred_by_item = {k: o for k, o in zip(keys, outs)}

    def build_detail(threshold: float | None = None) -> list[dict]:
        detail = []
        for i, row in enumerate(per_rec):
            rec = row["rec"]
            answers = row["answers"]
            items = row["items"]
            n_accepted = None
            fallback_fired = False
            if args.verifier_run:
                kept = []
                for j, item in enumerate(items):
                    item = dict(item)
                    if args.verifier_mode == "logit":
                        s = score_by_item.get((i, j), float("-inf"))
                        item["verifier_score"] = s
                        if s >= (args.score_threshold if threshold is None else threshold):
                            kept.append(item)
                    else:
                        out = pred_by_item.get((i, j), "")
                        item["verifier_pred"] = out
                        if norm(out).startswith("yes"):
                            kept.append(item)
                n_accepted = len(kept)   # logging only (added 2026-10-26)
                if not kept and args.verifier_fallback == "all":
                    kept = [dict(it) for it in items]
                    fallback_fired = bool(kept)
                items_out = kept
            else:
                items_out = [dict(it) for it in items]
            pred_list = [it["candidate"] for it in items_out]
            pred = " | ".join(pred_list[:args.max_pred_answers])
            scores = score_one(pred, answers)
            gold = {norm(a) for a in answers}
            cand = {norm(it["candidate"]) for it in items}
            detail.append({
                "qid": rec["id"],
                "hop": ncard_bucket(len(answers)),
                "n_answers": len(answers),
                "n_candidates": len(items),
                "n_masked": (sum(1 for j in range(len(items)) if (i, j) in masked)
                             if args.eval_evidence == "masked" else None),
                "n_pred": len(pred_list[:args.max_pred_answers]),
                "n_accepted": n_accepted,
                "fallback_fired": fallback_fired,
                "evidence_path": (shuffled_path.get(i)
                                  if args.eval_evidence == "shuffled" else None),
                "evidence_paths_matched": (
                    [[p, matched_path[(i, p)]] for p in dict.fromkeys(it["path"] for it in items)]
                    if args.eval_evidence == "shuffled_matched" else None),
                "answer_coverage": len(gold & cand) / len(gold) if gold else 0.0,
                "pred": pred,
                "gold": answers[:8],
                "candidate_preview": [
                    {**it, "gold": norm(it["candidate"]) in gold,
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
    metrics = _avg(detail)

    def write_score_dump(out_dir: Path) -> None:
        """Full per-candidate verifier scores, one line per question (added 2026-10-26)."""
        with open(out_dir / "candidate_scores.jsonl", "w", encoding="utf-8") as f:
            for i, row in enumerate(per_rec):
                f.write(json.dumps({
                    "qid": row["rec"]["id"], "hop": ncard_bucket(len(row["answers"])),
                    "gold": row["answers"], "eval_evidence": args.eval_evidence,
                    "candidates": [
                        {"candidate": it["candidate"], "path": it["path"], "dist": it["dist"],
                         "evidence": evidence_shown.get((i, j)),
                         "masked": (i, j) in masked,
                         "score": score_by_item.get((i, j))}
                        for j, it in enumerate(row["items"])],
                }, ensure_ascii=False) + "\n")

    matched_stats = {}
    if args.eval_evidence == "shuffled_matched":
        n_all = n_same_len = n_changed = 0
        for i, row in enumerate(per_rec):
            for it in row["items"]:
                donor = matched_path.get((i, it["path"]), it["path"])
                n_all += 1
                n_same_len += donor.count(" / ") == it["path"].count(" / ")
                n_changed += donor != it["path"]
        matched_stats = {"matched_same_hop_fraction": (n_same_len / n_all) if n_all else 0.0,
                         "matched_changed_fraction": (n_changed / n_all) if n_all else 0.0}
    run_name = args.run_name or (
        f"{args.split}_h{args.max_hops}_{'undir' if args.undirected else 'dir'}"
        f"{'_verifier' if args.verifier_run else ''}")
    out_dir = config.WEBQSP_EXECUTOR_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_name": run_name,
        "split": args.split,
        "max_hops": args.max_hops,
        "undirected": args.undirected,
        "keep_junk": args.keep_junk,
        "candidate_cap": args.candidate_cap,
        "verifier_run": args.verifier_run,
        "base_model": args.model,
        "verifier_mode": args.verifier_mode,
        "verifier_fallback": args.verifier_fallback,
        "eval_evidence": args.eval_evidence,
        "shuffle_seed": (args.shuffle_seed
                         if args.eval_evidence in ("shuffled", "shuffled_matched") else None),
        **matched_stats,
        "mask_rate": mask_rate if args.eval_evidence == "masked" else None,
        "mask_seed": mask_seed if args.eval_evidence == "masked" else None,
        "mask_unit": ("question x distinct path (sha256 draw, see metaqa_path_exec.mask_draw)"
                      if args.eval_evidence == "masked" else None),
        **(_mask_summary(detail) if args.eval_evidence == "masked" else {}),
        "score_threshold": args.score_threshold,
        "mean_candidates": sum(r["n_candidates"] for r in detail) / max(1, len(detail)),
        "mean_answer_coverage": sum(r["answer_coverage"] for r in detail) / max(1, len(detail)),
        "dump_scores": bool(args.dump_scores),
    }
    (out_dir / "eval.json").write_text(
        json.dumps({"tag": run_name, "metrics": metrics, "meta": meta}, indent=2),
        encoding="utf-8")
    (out_dir / "eval_detail.json").write_text(json.dumps(detail, ensure_ascii=False),
                                               encoding="utf-8")
    if args.dump_scores and args.verifier_run and args.verifier_mode == "logit":
        write_score_dump(out_dir)
    if args.sweep_thresholds:
        sweep = []
        for threshold in [float(x) for x in args.sweep_thresholds.split(",") if x.strip()]:
            rows = build_detail(threshold)
            sweep.append({"threshold": threshold, "metrics": _avg(rows)})
        (out_dir / "threshold_sweep.json").write_text(
            json.dumps(sweep, indent=2), encoding="utf-8")
    print(f"[wq-exec-eval] wrote {out_dir}")
    print(json.dumps({"metrics": metrics, "meta": meta}, indent=2)[:6000])


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--split", choices=["train", "dev", "test"], default="test")
    p.add_argument("--max-hops", type=int, default=2)
    p.add_argument("--max-visits", type=int, default=20000)
    p.add_argument("--max-pred-answers", type=int, default=128)
    p.add_argument("--undirected", action="store_true")
    p.add_argument("--keep-junk", action="store_true")

    p = sub.add_parser("build-verifier-data")
    p.add_argument("--policy", default="random")
    p.add_argument("--max-hops", type=int, default=2)
    p.add_argument("--max-visits", type=int, default=20000)
    p.add_argument("--undirected", action="store_true")
    p.add_argument("--keep-junk", action="store_true")
    p.add_argument("--pos-per-q", type=int, default=4)
    p.add_argument("--neg-per-q", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--evidence", choices=["path", "none"], default="path",
                   help="path = include local KG path in the prompt (grounded); "
                        "none = closed-book verifier data (question + candidate only)")

    p = sub.add_parser("eval")
    p.add_argument("--split", choices=["train", "dev", "test"], default="test")
    p.add_argument("--max-hops", type=int, default=2)
    p.add_argument("--max-visits", type=int, default=20000)
    p.add_argument("--candidate-cap", type=int, default=128)
    p.add_argument("--max-pred-answers", type=int, default=128)
    p.add_argument("--undirected", action="store_true")
    p.add_argument("--keep-junk", action="store_true")
    p.add_argument("--verifier-run", default=None)
    p.add_argument("--model", default=config.SMALL_MODEL)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--load-4bit", action="store_true")
    p.add_argument("--verifier-mode", choices=["generate", "logit"], default="generate")
    p.add_argument("--score-threshold", type=float, default=0.0)
    p.add_argument("--sweep-thresholds", default="")
    p.add_argument("--verifier-fallback", choices=["none", "all"], default="none")
    p.add_argument("--run-name", default=None)
    p.add_argument("--eval-evidence",
                   choices=["path", "none", "shuffled", "shuffled_matched", "masked"],
                   default="path",
                   help="path = show the local KG path to the verifier (grounded); "
                        "none = closed-book verification (question + candidate only); "
                        "shuffled = control: show another question's first-candidate path "
                        "(right shape, wrong content); "
                        "shuffled_matched = stricter control: each distinct own path is "
                        "replaced by another question's path of the same hop length; "
                        "masked = control: hide a --mask-rate fraction of each question's "
                        "distinct paths (those candidates get the closed-book prompt)")
    p.add_argument("--shuffle-seed", type=int, default=0,
                   help="RNG seed for --eval-evidence shuffled / shuffled_matched")
    p.add_argument("--mask-rate", type=float, default=0.3,
                   help="for --eval-evidence masked: Bernoulli rate per (question, path)")
    p.add_argument("--mask-seed", type=int, default=0,
                   help="for --eval-evidence masked: seed of the deterministic mask draw")
    p.add_argument("--dump-scores", action="store_true",
                   help="write candidate_scores.jsonl with every candidate's verifier score")

    args = ap.parse_args()
    if args.cmd == "probe":
        probe(args)
    elif args.cmd == "build-verifier-data":
        build_verifier_data(args)
    elif args.cmd == "eval":
        eval_verifier(args)


if __name__ == "__main__":
    main()
