"""Stage 4 (KQA Pro) — selection policies for the structural re-test.

GLOBAL low/high selection (no _strat — KQA's program-length difficulty axis is a
weak proxy, and global top-K is the realistic "select by signal" setup). n_answers
is dropped (single-answer). Signals:
  composite      = mean z-score of the structural signals
  structural     = clustering / core / degree / subgraph
  spectral (LQS) = lqs (combined) + fiedler (λ2) / invkf (1/Kirchhoff) / sentropy
                   — needs data/kqapro/lqs_features.parquet (build: kqapro_lqs.py)

Writes training-ready subsets (qid, question, answers) to KQAPRO_SELECTION_DIR.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

import config
from load_kqapro import _answer_type

STRUCT_SIGNALS = ["topic_clustering", "topic_core", "log_topic_deg", "topic_pagerank",
                  "log_subgraph_n_nodes", "log_n_paths"]
STRUCT_SINGLE = [("composite", "composite"), ("topic_clustering", "clustering"),
                 ("topic_core", "core"), ("topic_deg", "degree"),
                 ("subgraph_n_nodes", "subgraph")]
LQS_SINGLE = [("lqs", "lqs"), ("lambda2", "fiedler"),
              ("inv_kf", "invkf"), ("spectral_entropy", "sentropy")]


def zscore(s: pd.Series) -> pd.Series:
    mu, sd = s.mean(), s.std()
    return (s - mu) / sd if sd and not np.isnan(sd) else s * 0.0


def load_pool() -> pd.DataFrame:
    df = pd.read_parquet(config.KQAPRO_FEATURES_PATH)
    qa = {}
    with open(config.KQAPRO_ALIGN_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                a = json.loads(line)
            except json.JSONDecodeError:
                continue
            qa[a["qid"]] = {"question": a["question"], "answers": a["answers"]}
    df = df[df["qid"].isin(qa)].copy()
    df["question"] = df["qid"].map(lambda q: qa[q]["question"])
    df["answers"] = df["qid"].map(lambda q: qa[q]["answers"])
    # merge spectral-LQS columns if the table is present
    if config.KQAPRO_LQS_FEATURES_PATH.exists():
        lqs = pd.read_parquet(config.KQAPRO_LQS_FEATURES_PATH)
        cols = [c for c in ["lqs", "lambda2", "inv_kf", "spectral_entropy"] if c in lqs.columns]
        df = df.merge(lqs[["qid"] + cols], on="qid", how="left")
        print(f"[kqa-select] merged LQS ({df['lqs'].notna().sum()}/{len(df)} non-NaN)", file=sys.stderr)
    else:
        print(f"[kqa-select] no {config.KQAPRO_LQS_FEATURES_PATH.name}; skipping lqs_* policies "
              f"(build: python src/kqapro_lqs.py)", file=sys.stderr)
    return df


def select_policies(df: pd.DataFrame, budget: int, seed: int) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["composite"] = pd.concat([zscore(df[c].astype(float)) for c in STRUCT_SIGNALS
                                 if c in df.columns], axis=1).mean(axis=1)
    out = {"random": df.iloc[rng.permutation(len(df))[:budget]]}
    for col, short in STRUCT_SINGLE + LQS_SINGLE:        # global low/high, no strat
        if col in df.columns:
            d = df.dropna(subset=[col])
            out[f"{short}_low"] = d.nsmallest(budget, col)
            out[f"{short}_high"] = d.nlargest(budget, col)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=config.KQAPRO_SELECTION_BUDGET)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--entity-only", action="store_true",
                    help="keep only questions whose answer is a named ENTITY (drop number/date/"
                         "boolean literals) so structural signals aren't just an answer-type proxy")
    args = ap.parse_args()
    config.KQAPRO_SELECTION_DIR.mkdir(parents=True, exist_ok=True)

    df = load_pool()
    if args.entity_only:
        before = len(df)
        df = df[df["answers"].map(lambda a: bool(a) and _answer_type(a[0]) == "entity")].copy()
        print(f"[kqa-select] ENTITY-ONLY: kept {len(df)}/{before} (literals dropped); "
              f"keep --budget <= ~{len(df)//2} so high/low stay disjoint", file=sys.stderr)
    print(f"[kqa-select] pool={len(df)}, budget={args.budget}", file=sys.stderr)
    if 2 * args.budget > len(df):
        print(f"[kqa-select] WARNING: 2*budget ({2 * args.budget}) > pool ({len(df)}) — "
              f"high/low subsets will OVERLAP; lower --budget for a clean contrast", file=sys.stderr)
    subs = select_policies(df, args.budget, args.seed)
    summary = {}
    for name, sub in subs.items():
        path = config.KQAPRO_SELECTION_DIR / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for _, r in sub.iterrows():
                f.write(json.dumps({"qid": r["qid"], "diff": r["diff"],
                                    "question": r["question"],
                                    "answers": list(r["answers"])}, ensure_ascii=False) + "\n")
        s = {"n": len(sub), "diff_dist": sub["diff"].value_counts().to_dict(),
             "mean_clustering": round(float(sub["topic_clustering"].mean()), 3),
             "mean_core": round(float(sub["topic_core"].mean()), 2),
             "mean_deg": round(float(sub["topic_deg"].mean()), 1)}
        if "lqs" in sub.columns:
            s["mean_lqs"] = round(float(sub["lqs"].mean()), 4)
        summary[name] = s
    print("\n=== KQA selection summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
