"""Stage 1 — Align questions to the KG.

Builds a candidate POOL sampled from the train split (stratified by hop), then
for each question:
  * links the topic entity + answer entities to KG nodes (case-insensitive),
  * computes bounded BFS distances topic -> answers,
  * enumerates bounded connecting paths and records the reasoning subgraph size.

We featurize a sampled pool (not all 329k train questions) because the selection
experiment picks a small subset from a fixed candidate pool — the standard
data-selection setup — and it keeps path enumeration tractable.

Output: results/aligned/aligned_train.jsonl  (one record per pooled question)
Also prints a sanity report (link coverage + reachability vs gold hop).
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
from load_metaqa import load_graph, load_name_index, load_qa

DEFAULT_PER_HOP = 4000
MAX_ANSWERS_FOR_PATHS = 12   # cap answer nodes used in distance/path search


def link(name_index: dict[str, list[str]], surface: str) -> list[str]:
    return name_index.get(surface.strip().lower(), [])


def build_pool(per_hop: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    by_hop: dict[int, list[dict]] = defaultdict(list)
    for r in load_qa("train"):
        by_hop[r["hop"]].append(r)
    pool: list[dict] = []
    for hop in config.HOPS:
        recs = by_hop[hop]
        rng.shuffle(recs)
        pool.extend(recs[:per_hop])
    rng.shuffle(pool)
    return pool


def align_record(g, name_index, rec: dict, *, max_paths: int, max_visits: int) -> dict:
    hop = rec["hop"]
    topic_nodes = link(name_index, rec["topic_entity"])
    answer_nodes: list[str] = []
    seen = set()
    for a in rec["answers"]:
        for n in link(name_index, a):
            if n not in seen:
                seen.add(n)
                answer_nodes.append(n)

    ans_targets = set(answer_nodes[:MAX_ANSWERS_FOR_PATHS])

    # bounded distances topic -> answers (min across topic nodes)
    dist: dict[str, int] = {}
    for s in topic_nodes:
        d = pf.bounded_distances(g, s, ans_targets, max_hops=hop, max_visits=max_visits)
        for k, v in d.items():
            if k not in dist or v < dist[k]:
                dist[k] = v
    dists = sorted(dist.values())

    # bounded connecting paths (proxy for path multiplicity + subgraph size)
    paths = pf.find_paths_between_sets(
        g, topic_nodes, list(ans_targets),
        max_hops=hop, max_paths_per_pair=max_paths, max_visits=max_visits,
    )
    sg_nodes = pf.subgraph_nodes(paths)
    sg_triples = pf.paths_to_triples(paths)

    return {
        "qid": rec["qid"],
        "hop": hop,
        "question": rec["question"],
        "topic_entity": rec["topic_entity"],
        "answers": rec["answers"],
        "n_answers": len(rec["answers"]),
        "topic_nodes": topic_nodes,
        "answer_nodes": answer_nodes[:50],   # capped; for node-metric aggregation
        "n_topic_linked": len(topic_nodes),
        "n_answer_linked": len(answer_nodes),
        "ans_link_rate": (len(answer_nodes) / len(rec["answers"])) if rec["answers"] else 0.0,
        "n_answers_reached": len(dists),
        "min_dist": dists[0] if dists else None,
        "max_dist": dists[-1] if dists else None,
        "n_paths": len(paths),
        "subgraph_n_nodes": len(sg_nodes),
        "subgraph_n_triples": len(sg_triples),
        # store a few example paths for inspection / later augmentation
        "sample_paths": [[list(tr) for tr in p] for p in paths[:5]],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-hop", type=int, default=DEFAULT_PER_HOP)
    ap.add_argument("--max-paths", type=int, default=8)
    ap.add_argument("--max-visits", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    config.ensure_dirs()
    print("[align] loading graph + name index...", file=sys.stderr)
    g = load_graph()
    name_index = load_name_index()

    pool = build_pool(args.per_hop, seed=args.seed)
    print(f"[align] pool size={len(pool)} (≈{args.per_hop}/hop)", file=sys.stderr)

    out_path = config.ALIGN_DIR / "aligned_train.jsonl"
    aligned: list[dict] = []
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in tqdm(pool, desc="align"):
            ar = align_record(g, name_index, rec,
                              max_paths=args.max_paths, max_visits=args.max_visits)
            aligned.append(ar)
            f.write(json.dumps(ar, ensure_ascii=False) + "\n")
    print(f"[align] wrote {out_path} ({len(aligned)} records)", file=sys.stderr)

    # ---- sanity report ----
    print("\n=== Stage 1 sanity report ===")
    by_hop: dict[int, list[dict]] = defaultdict(list)
    for a in aligned:
        by_hop[a["hop"]].append(a)
    print(f"{'hop':>3} {'n':>6} {'topic_linked%':>13} {'ans_linked%':>12} "
          f"{'reachable%':>11} {'mindist==hop%':>14} {'avg_npaths':>11} {'avg_sgN':>8}")
    for hop in config.HOPS:
        rs = by_hop[hop]
        n = len(rs)
        if not n:
            continue
        topic_ok = sum(1 for a in rs if a["n_topic_linked"] > 0) / n
        ans_ok = sum(1 for a in rs if a["n_answer_linked"] > 0) / n
        reach = sum(1 for a in rs if a["n_answers_reached"] > 0) / n
        exact = sum(1 for a in rs if a["min_dist"] == hop) / n
        avg_paths = sum(a["n_paths"] for a in rs) / n
        avg_sg = sum(a["subgraph_n_nodes"] for a in rs) / n
        print(f"{hop:>3} {n:>6} {topic_ok*100:>12.1f}% {ans_ok*100:>11.1f}% "
              f"{reach*100:>10.1f}% {exact*100:>13.1f}% {avg_paths:>11.2f} {avg_sg:>8.2f}")


if __name__ == "__main__":
    main()
