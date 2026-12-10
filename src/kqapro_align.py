"""Stage 1 (KQA Pro) — align questions to the KB.

Builds a candidate pool from train (questions that have >=1 linkable topic entity,
stratified by program-length difficulty bucket), then for each:
  * link topic entities (Find inputs) + answer (if it's an entity) to KB nodes,
  * bounded BFS distances + connecting paths topic -> answer.

KQA differs from MetaQA: no hop label (use program length / step-bucket as the
difficulty axis), and answers are often number/boolean (no KB node) — those still
get topic-centric structural features, just no topic->answer path.

Output: data/kqapro/aligned_train.jsonl  + a sanity report.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict

from tqdm import tqdm

import config
import path_finder as pf
from load_kqapro import load_graph, load_name_index, load_qa

DEFAULT_PER_BUCKET = 4000
MAX_ANS_FOR_PATHS = 8


def step_bucket(n: int) -> str:
    for lo, hi, lab in config.KQAPRO_STEP_BUCKETS:
        if lo <= n <= hi:
            return lab
    return config.KQAPRO_STEP_BUCKETS[-1][2]


def link(name_index, surface: str) -> list[str]:
    return name_index.get(surface.strip().lower(), [])


def build_pool(name_index, per_bucket: int, seed: int = 0) -> list[dict]:
    """Sample train questions that have >=1 linkable topic entity, stratified by
    step-bucket so all difficulty levels are covered."""
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for r in load_qa("train"):
        if any(link(name_index, t) for t in r["topic_entities"]):
            by_bucket[step_bucket(r["n_steps"])].append(r)
    pool = []
    for _, _, lab in config.KQAPRO_STEP_BUCKETS:
        recs = by_bucket.get(lab, [])
        rng.shuffle(recs)
        pool.extend(recs[:per_bucket])
    rng.shuffle(pool)
    return pool


def align_record(g, name_index, rec, *, max_paths, max_visits, max_hops) -> dict:
    topic_nodes, seen = [], set()
    for t in rec["topic_entities"]:
        for n in link(name_index, t):
            if n not in seen:
                seen.add(n); topic_nodes.append(n)
    answer_nodes = link(name_index, rec["answer"]) if rec["answer_type"] == "entity" else []
    ans_targets = set(answer_nodes[:MAX_ANS_FOR_PATHS])

    dist = {}
    for s in topic_nodes:
        for k, v in pf.bounded_distances(g, s, ans_targets, max_hops=max_hops, max_visits=max_visits).items():
            if k not in dist or v < dist[k]:
                dist[k] = v
    dists = sorted(dist.values())

    paths = pf.find_paths_between_sets(g, topic_nodes, list(ans_targets),
                                       max_hops=max_hops, max_paths_per_pair=max_paths,
                                       max_visits=max_visits)
    sg_nodes = pf.subgraph_nodes(paths)
    sg_triples = pf.paths_to_triples(paths)
    return {
        "qid": rec["qid"], "n_steps": rec["n_steps"], "diff": step_bucket(rec["n_steps"]),
        "question": rec["question"], "answer": rec["answer"], "answers": rec["answers"],
        "answer_type": rec["answer_type"], "topic_entities": rec["topic_entities"],
        "topic_nodes": topic_nodes[:20], "answer_nodes": answer_nodes[:20],
        "n_topic_linked": len(topic_nodes), "n_answer_linked": len(answer_nodes),
        "n_answers_reached": len(dists), "min_dist": dists[0] if dists else None,
        "max_dist": dists[-1] if dists else None,
        "n_paths": len(paths), "subgraph_n_nodes": len(sg_nodes),
        "subgraph_n_triples": len(sg_triples),
        "sample_paths": [[list(tr) for tr in p] for p in paths[:5]],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-bucket", type=int, default=2500)
    ap.add_argument("--max-paths", type=int, default=6)
    ap.add_argument("--max-visits", type=int, default=8000)
    ap.add_argument("--max-hops", type=int, default=3)   # dense KG -> cap at 3 for speed
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("[kqa-align] loading graph + name index...", file=sys.stderr)
    g = load_graph(); name_index = load_name_index()
    pool = build_pool(name_index, args.per_bucket, seed=args.seed)
    print(f"[kqa-align] pool size={len(pool)} (≈{args.per_bucket}/bucket)", file=sys.stderr)

    aligned = []
    with open(config.KQAPRO_ALIGN_PATH, "w", encoding="utf-8") as f:
        for rec in tqdm(pool, desc="kqa-align"):
            ar = align_record(g, name_index, rec, max_paths=args.max_paths,
                              max_visits=args.max_visits, max_hops=args.max_hops)
            aligned.append(ar)
            f.write(json.dumps(ar, ensure_ascii=False) + "\n")
    print(f"[kqa-align] wrote {config.KQAPRO_ALIGN_PATH} ({len(aligned)} records)", file=sys.stderr)

    print("\n=== Stage 1 (KQA) sanity ===")
    by = defaultdict(list)
    for a in aligned:
        by[a["diff"]].append(a)
    hdr = f"{'bucket':>8} {'n':>6} {'topic_link%':>11} {'ans=entity%':>12} {'ans_link%':>10} {'reach%':>8} {'avg_sgN':>8}"
    print(hdr)
    for _, _, lab in config.KQAPRO_STEP_BUCKETS:
        rs = by.get(lab, [])
        if not rs:
            continue
        n = len(rs)
        topic = sum(1 for a in rs if a["n_topic_linked"]) / n
        is_ent = sum(1 for a in rs if a["answer_type"] == "entity") / n
        ans = sum(1 for a in rs if a["n_answer_linked"]) / n
        reach = sum(1 for a in rs if a["n_answers_reached"]) / n
        sg = sum(a["subgraph_n_nodes"] for a in rs) / n
        print(f"{lab:>8} {n:>6} {topic*100:>10.1f}% {is_ent*100:>11.1f}% {ans*100:>9.1f}% {reach*100:>7.1f}% {sg:>8.2f}")


if __name__ == "__main__":
    main()
