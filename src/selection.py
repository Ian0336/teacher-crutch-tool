"""Stage 4 — Selection policies.

From the featurized candidate pool, pick a fixed budget of training examples under
several policies, so Stage 5 can test whether KG-signal-based selection beats
random. Each subset is written as a training-ready JSONL (qid, hop, question,
answers).

Policies:
  random          uniform baseline (the thing to beat)
  hop_stratified  equal examples per hop (difficulty-balanced)
  composite_high  top-K by a z-scored "reasoning structure / difficulty" score
  composite_low   bottom-K by the same score (anti-selection control)
  subgraph_high   top-K by reasoning-subgraph size (single-signal probe)
  degree_high     top-K by topic-entity degree / popularity (single-signal probe)
  lqs_low/high    bottom/top-K by spectral LQS, plus _strat per-hop variants
                  (INDEPENDENT track; needs results/lqs_features.parquet)

The composite combines degree, coverage and path terms
but at the question level: composite = mean z-score of
[hop, log_subgraph_n_nodes, log_n_paths, log_n_answers, topic_core].

The lqs_* policies are a SEPARATE spectral track (Fiedler / Kirchhoff / spectral
entropy; see features.py part 3). They are intentionally NOT folded into the
composite score, so the two signal families stay comparable in isolation.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

import config

COMPOSITE_SIGNALS = ["hop", "log_subgraph_n_nodes", "log_n_paths",
                     "log_n_answers", "topic_core"]

# n_answers-matched policies: exact-value bins 1..10, then coarse tail bins.
# Matching FREEZES answer-set cardinality so any residual selection effect is
# attributable to the signal itself (structure/spectral), not n_answers.
def _nans_bin(n: int):
    if n <= 10:
        return int(n)
    if n <= 15:
        return "11-15"
    if n <= 25:
        return "16-25"
    return "26+"


def _matched_counts(ref: pd.DataFrame) -> dict:
    return ref["n_answers"].map(_nans_bin).value_counts().to_dict()


def select_matched(df: pd.DataFrame, counts: dict, col: str | None,
                   take_high: bool = False, rng=None) -> pd.DataFrame:
    """Within each n_answers bin take exactly counts[bin] rows: top/bottom by `col`,
    or a seeded random sample when col is None (the matched-random baseline)."""
    bins = df["n_answers"].map(_nans_bin)
    parts = []
    for b, c in counts.items():
        sub = df[bins == b]
        take = min(int(c), len(sub))
        if col is None:
            sub = sub.iloc[rng.permutation(len(sub))[:take]]
        else:
            sub = sub.nlargest(take, col) if take_high else sub.nsmallest(take, col)
        parts.append(sub)
    return pd.concat(parts)


def zscore(s: pd.Series) -> pd.Series:
    mu, sd = s.mean(), s.std()
    return (s - mu) / sd if sd and not np.isnan(sd) else s * 0.0


def load_pool() -> pd.DataFrame:
    feats = pd.read_parquet(config.FEATURES_PATH)
    # attach question + answers from the aligned records (needed for training)
    qa = {}
    with open(config.ALIGN_DIR / "aligned_train.jsonl", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            qa[a["qid"]] = {"question": a["question"], "answers": a["answers"]}
    feats["question"] = feats["qid"].map(lambda q: qa[q]["question"])
    feats["answers"] = feats["qid"].map(lambda q: qa[q]["answers"])
    return feats


def composite_score(df: pd.DataFrame) -> pd.Series:
    zs = [zscore(df[c].astype(float)) for c in COMPOSITE_SIGNALS if c in df.columns]
    return pd.concat(zs, axis=1).mean(axis=1)


def select_policies(df: pd.DataFrame, budget: int, seed: int) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["composite"] = composite_score(df)
    out: dict[str, pd.DataFrame] = {}

    out["random"] = df.iloc[rng.permutation(len(df))[:budget]]

    # hop-stratified: equal per hop
    per = budget // len(config.HOPS)
    parts = []
    for hop in config.HOPS:
        sub = df[df["hop"] == hop]
        take = min(per, len(sub))
        parts.append(sub.iloc[rng.permutation(len(sub))[:take]])
    out["hop_stratified"] = pd.concat(parts)

    out["composite_high"] = df.nlargest(budget, "composite")
    out["composite_low"] = df.nsmallest(budget, "composite")
    out["subgraph_high"] = df.nlargest(budget, "subgraph_n_nodes")
    out["degree_high"] = df.nlargest(budget, "topic_deg")

    # distribution-controlled: top/bottom composite WITHIN each hop (equal per hop).
    # Isolates the signal effect from the hop-distribution effect — compare against
    # hop_stratified, which is random within the same hop mix.
    hi, lo = [], []
    for hop in config.HOPS:
        sub = df[df["hop"] == hop]
        take = min(per, len(sub))
        hi.append(sub.nlargest(take, "composite"))
        lo.append(sub.nsmallest(take, "composite"))
    out["composite_high_strat"] = pd.concat(hi)
    out["composite_low_strat"] = pd.concat(lo)

    # ---- single-signal disentangling (within-hop low/high by ONE signal) ----
    # The composite mixes hop + n_answers + subgraph + paths. These per-signal,
    # hop-balanced policies isolate which component drives the effect. Hypothesis:
    # n_answers (answer-set size -> noisy single-answer target) dominates, NOT
    # structural richness per se. Compare each pair against hop_stratified
    # (random within the same hop mix).
    for sig, short in [("n_answers", "nans"), ("subgraph_n_nodes", "subg"),
                       ("n_paths", "paths")]:
        out[f"{short}_low"] = df.nsmallest(budget, sig)
        out[f"{short}_high"] = df.nlargest(budget, sig)
        lo_p, hi_p = [], []
        for hop in config.HOPS:
            sub = df[df["hop"] == hop]
            take = min(per, len(sub))
            lo_p.append(sub.nsmallest(take, sig))
            hi_p.append(sub.nlargest(take, sig))
        out[f"{short}_low_strat"] = pd.concat(lo_p)
        out[f"{short}_high_strat"] = pd.concat(hi_p)

    # ---- n_answers-MATCHED (fixed cardinality; the residual-KG-value test) ----
    counts = _matched_counts(out["random"])
    out["mrandom"] = select_matched(df, counts, None, rng=rng)
    out["mcomposite_low"] = select_matched(df, counts, "composite", take_high=False)
    out["mcomposite_high"] = select_matched(df, counts, "composite", take_high=True)
    out["msubg_low"] = select_matched(df, counts, "subgraph_n_nodes", take_high=False)
    out["msubg_high"] = select_matched(df, counts, "subgraph_n_nodes", take_high=True)
    return out


# ---------------------------------------------------------------------------
# Independent spectral-LQS policies (NOT mixed into the composite score).
# Requires results/lqs_features.parquet  (build: python src/features.py --lqs).
# Lower LQS = more bottlenecked / structurally fragile local subgraph.
# ---------------------------------------------------------------------------
def load_lqs() -> pd.DataFrame | None:
    if not config.LQS_FEATURES_PATH.exists():
        return None
    return pd.read_parquet(config.LQS_FEATURES_PATH)


# the combined LQS plus its three spectral components — disentangle the LQS the
# same way we disentangled the composite. Lower = more bottlenecked / fragile.
LQS_SIGNALS = [
    ("lqs", "lqs"),                      # combined spectral score
    ("lambda2", "fiedler"),              # Fiedler value / algebraic connectivity
    ("inv_kf", "invkf"),                 # 1 / Kirchhoff index (high = well-connected)
    ("spectral_entropy", "sentropy"),    # normalized spectral entropy
]


def _low_high_by(df: pd.DataFrame, col: str, short: str, budget: int, per: int) -> dict:
    """low/high (global) + low_strat/high_strat (within-hop, equal per hop) by ONE column."""
    d = df.dropna(subset=[col])
    out = {f"{short}_low": d.nsmallest(budget, col),
           f"{short}_high": d.nlargest(budget, col)}
    lo, hi = [], []
    for hop in config.HOPS:
        sub = d[d["hop"] == hop]
        take = min(per, len(sub))
        lo.append(sub.nsmallest(take, col))
        hi.append(sub.nlargest(take, col))
    out[f"{short}_low_strat"] = pd.concat(lo)
    out[f"{short}_high_strat"] = pd.concat(hi)
    return out


def select_lqs_policies(df: pd.DataFrame, budget: int, seed: int,
                        matched_counts: dict | None = None) -> dict[str, pd.DataFrame]:
    """Pool merged with the LQS table. Produces low/high + low_strat/high_strat for the
    combined `lqs` AND each spectral component (fiedler / invkf / sentropy), so we can
    see which spectral signal drives the LQS selection effect."""
    per = budget // len(config.HOPS)
    out: dict[str, pd.DataFrame] = {}
    for col, short in LQS_SIGNALS:
        if col in df.columns:
            out.update(_low_high_by(df, col, short, budget, per))
    if matched_counts and "lqs" in df.columns:   # n_answers-matched spectral probes
        d = df.dropna(subset=["lqs"])
        out["mlqs_high"] = select_matched(d, matched_counts, "lqs", take_high=True)
        out["mlqs_low"] = select_matched(d, matched_counts, "lqs", take_high=False)
    return out


def _subset_summary(sub: pd.DataFrame) -> dict:
    hop_dist = sub["hop"].value_counts().sort_index().to_dict()
    return {
        "n": len(sub),
        "hop_dist": {int(k): int(v) for k, v in hop_dist.items()},
        "mean_subgraph_n_nodes": round(float(sub["subgraph_n_nodes"].mean()), 2),
        "mean_n_paths": round(float(sub["n_paths"].mean()), 2),
        "mean_n_answers": round(float(sub["n_answers"].mean()), 2),
        "mean_topic_deg": round(float(sub["topic_deg"].mean()), 2),
    }


def write_subset(name: str, sub: pd.DataFrame) -> None:
    path = config.SELECTION_DIR / f"{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for _, r in sub.iterrows():
            f.write(json.dumps({"qid": r["qid"], "hop": int(r["hop"]),
                                "question": r["question"],
                                "answers": list(r["answers"])}, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=config.SELECTION_BUDGET)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    config.ensure_dirs()
    df = load_pool()
    print(f"[select] pool={len(df)}, budget={args.budget}", file=sys.stderr)
    subsets = select_policies(df, args.budget, args.seed)

    summary = {}
    for name, sub in subsets.items():
        write_subset(name, sub)
        summary[name] = _subset_summary(sub)

    # independent spectral-LQS policies — only when the LQS table is present
    lqs_df = load_lqs()
    if lqs_df is not None:
        spectral_cols = [c for c in ["lqs", "lambda2", "inv_kf", "spectral_entropy"]
                         if c in lqs_df.columns]
        merged = df.merge(lqs_df[["qid"] + spectral_cols], on="qid", how="inner")
        usable = int(merged["lqs"].notna().sum())
        print(f"[select] LQS table found ({usable}/{len(merged)} usable) "
              f"-> adding lqs_* + per-component (fiedler/invkf/sentropy) policies",
              file=sys.stderr)
        for name, sub in select_lqs_policies(merged, args.budget, args.seed,
                                             matched_counts=_matched_counts(subsets["random"])).items():
            write_subset(name, sub)
            s = _subset_summary(sub)
            for c in spectral_cols:
                s[f"mean_{c}"] = round(float(sub[c].mean()), 4)
            summary[name] = s
    else:
        print(f"[select] no {config.LQS_FEATURES_PATH.name}; skipping lqs_* policies "
              f"(build with: python src/features.py --lqs)", file=sys.stderr)

    (config.SELECTION_DIR / "selection_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== selection summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
