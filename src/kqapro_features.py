"""Stage 2 (KQA Pro) — KG signals on the richer Wikidata-subset KB.

Reuses features.precompute_node_metrics (generic, takes any graph) for the global
per-node topology, then assembles per-question signals from the KQA aligned records.

Differences vs MetaQA features:
  * difficulty axis = n_steps / step-bucket (no hop label),
  * NO n_answers signal (KQA is single-answer),
  * adds KQA-specific node richness: topic n_attr / n_concepts,
  * answer-centric + path/subgraph features only when the answer is a linked entity.

Output: results/kqapro_features.parquet
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

import config
import features as feat                     # reuse precompute_node_metrics
from load_kqapro import load_graph


def load_node_metrics(force: bool = False) -> pd.DataFrame:
    if config.KQAPRO_NODE_METRICS_PATH.exists() and not force:
        return pd.read_parquet(config.KQAPRO_NODE_METRICS_PATH)
    g = load_graph()
    df = feat.precompute_node_metrics(g)     # node, kind, deg, deg_multi, pagerank, clustering, core
    # KQA-specific node richness (entity attribute / type counts)
    df["n_attr"] = pd.Series({n: a.get("n_attr", 0) for n, a in g.nodes(data=True)})
    df["n_concepts"] = pd.Series({n: a.get("n_concepts", 0) for n, a in g.nodes(data=True)})
    df.to_parquet(config.KQAPRO_NODE_METRICS_PATH)
    print(f"[kqa-features] wrote {config.KQAPRO_NODE_METRICS_PATH} ({len(df)} nodes)", file=sys.stderr)
    return df


def _agg(metric: dict, nodes: list[str], how: str) -> float:
    vals = [metric[n] for n in nodes if n in metric]
    if not vals:
        return np.nan
    return float({"mean": np.mean, "max": np.max, "min": np.min}[how](vals))


def build_features(nm: pd.DataFrame) -> pd.DataFrame:
    deg, pr = nm["deg"].to_dict(), nm["pagerank"].to_dict()
    clus, core = nm["clustering"].to_dict(), nm["core"].to_dict()
    nattr, nconc = nm["n_attr"].to_dict(), nm["n_concepts"].to_dict()
    kind = nm["kind"].to_dict()

    rows = []
    with open(config.KQAPRO_ALIGN_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:                              # align may have been killed mid-write
                a = json.loads(line)
            except json.JSONDecodeError:
                continue
            tn, an = a["topic_nodes"], a.get("answer_nodes", [])
            rows.append({
                "qid": a["qid"], "diff": a["diff"], "answer_type": a["answer_type"],
                # difficulty axis (program complexity, no hop in KQA)
                "n_steps": a["n_steps"],
                "min_dist": a["min_dist"] if a["min_dist"] is not None else np.nan,
                "max_dist": a["max_dist"] if a["max_dist"] is not None else np.nan,
                # reasoning structure (answer-path; sparse — only when answer is a linked entity)
                "n_paths": a["n_paths"], "subgraph_n_nodes": a["subgraph_n_nodes"],
                "subgraph_n_triples": a["subgraph_n_triples"],
                "answer_linked": int(a["n_answer_linked"] > 0),
                # topic centrality (the core structural re-test — always available)
                "topic_deg": _agg(deg, tn, "mean"), "topic_pagerank": _agg(pr, tn, "mean"),
                "topic_clustering": _agg(clus, tn, "mean"), "topic_core": _agg(core, tn, "mean"),
                "topic_n_attr": _agg(nattr, tn, "mean"), "topic_n_concepts": _agg(nconc, tn, "mean"),
                "topic_kind": (kind.get(tn[0]) if tn else "?"),
                # answer centrality (only when answer is a linked entity)
                "ans_deg_mean": _agg(deg, an, "mean"), "ans_deg_max": _agg(deg, an, "max"),
                "ans_pagerank_mean": _agg(pr, an, "mean"), "ans_core_mean": _agg(core, an, "mean"),
                "n_topic_linked": a["n_topic_linked"], "n_answer_linked": a["n_answer_linked"],
            })
    df = pd.DataFrame(rows)
    for c in ["n_paths", "subgraph_n_nodes", "subgraph_n_triples", "n_steps",
              "topic_deg", "topic_n_attr", "ans_deg_mean", "ans_deg_max"]:
        df[f"log_{c}"] = np.log1p(df[c].astype(float))
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-metrics", action="store_true")
    args = ap.parse_args()
    config.kqapro_ensure_dirs()
    (config.ROOT / "results").mkdir(exist_ok=True)

    nm = load_node_metrics(force=args.force_metrics)
    print(f"[kqa-features] node metrics: {len(nm)} nodes, cols={list(nm.columns)}", file=sys.stderr)

    df = build_features(nm)
    df.to_parquet(config.KQAPRO_FEATURES_PATH)
    print(f"[kqa-features] wrote {config.KQAPRO_FEATURES_PATH} ({len(df)} rows, {df.shape[1]} cols)",
          file=sys.stderr)
    print("\n=== KQA feature summary ===")
    print(df.describe(include="all").T.to_string())
    print("\n=== NaN counts ===")
    print(df.isna().sum()[df.isna().sum() > 0].to_string() or " none")


if __name__ == "__main__":
    main()
