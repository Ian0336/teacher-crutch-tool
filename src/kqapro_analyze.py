"""Stage 3 (KQA Pro) — do KG signals track difficulty on the richer KG?

Correlates each per-example signal against program-length difficulty (n_steps),
and spotlights the *structural* signals (clustering / core / degree / pagerank)
that were degenerate on MetaQA's near-bipartite KG — to see whether they carry
real, varied signal on KQA Pro's dense Wikidata-subset KG.

Reuses analyze.py's spearman helpers. No training needed (cheap, no GPU).
Output: results/analysis/kqapro_*.png + kqapro_findings.md
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
import analyze  # noqa: E402  (reuse numeric_signals + spearman_table)

# constant / non-signal columns to drop
DROP = {"qid", "diff", "answer_type", "topic_kind", "n_concepts", "topic_n_concepts",
        "log_topic_n_concepts"}
STRUCTURAL = ["topic_clustering", "topic_core", "topic_deg", "topic_pagerank",
              "topic_n_attr", "subgraph_n_nodes", "n_paths"]


def main() -> None:
    config.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(config.KQAPRO_FEATURES_PATH)
    signals = [c for c in analyze.numeric_signals(df) if c not in DROP]
    print(f"[kqa-analyze] {len(df)} examples, {len(signals)} numeric signals", file=sys.stderr)

    # (a) correlation with program-length difficulty
    tbl = analyze.spearman_table(df, "n_steps", signals)
    print("\n=== Spearman(signal, n_steps) — KQA Pro ===")
    print(tbl.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 6))
    t = tbl[tbl["signal"] != "n_steps"]
    ax.barh(t["signal"][::-1], t["rho"][::-1], color="#a5683a")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Spearman ρ with n_steps (program length)")
    ax.set_title("KQA Pro: KG signal vs difficulty")
    fig.tight_layout(); fig.savefig(config.ANALYSIS_DIR / "kqapro_corr_vs_steps.png", dpi=130)
    plt.close(fig)

    # (b) structural-signal spotlight: do they actually vary here? (vs MetaQA degenerate)
    print("\n=== structural-signal variation (KQA Pro) ===")
    spot = []
    for c in STRUCTURAL:
        if c in df.columns:
            s = df[c].dropna()
            spot.append({"signal": c, "mean": s.mean(), "std": s.std(),
                         "cv": (s.std() / s.mean()) if s.mean() else np.nan,
                         "min": s.min(), "max": s.max()})
    spot = pd.DataFrame(spot)
    print(spot.to_string(index=False))

    # boxplots of the top structural signals across difficulty buckets
    order = [b[2] for b in config.KQAPRO_STEP_BUCKETS]
    top = [c for c in tbl["signal"] if c in STRUCTURAL][:4] or STRUCTURAL[:4]
    fig, axes = plt.subplots(1, len(top), figsize=(4 * len(top), 4))
    for ax, sig in zip(np.atleast_1d(axes), top):
        data = [df[df["diff"] == b][sig].dropna().values for b in order]
        ax.boxplot(data, tick_labels=order, showfliers=False)
        ax.set_title(sig); ax.tick_params(axis="x", rotation=20)
    fig.suptitle("KQA Pro: structural signals across program-length buckets")
    fig.tight_layout(); fig.savefig(config.ANALYSIS_DIR / "kqapro_signals_by_diff.png", dpi=130)
    plt.close(fig)

    lines = ["# KQA Pro — KG signal vs difficulty (n_steps)\n",
             f"Pool: {len(df)} questions, {len(signals)} signals.\n",
             "## Spearman ρ with n_steps\n", tbl.to_markdown(index=False),
             "\n## Structural-signal variation (vs MetaQA's near-zero clustering)\n",
             spot.to_markdown(index=False)]
    (config.ANALYSIS_DIR / "kqapro_findings.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[kqa-analyze] wrote plots + kqapro_findings.md to {config.ANALYSIS_DIR}", file=sys.stderr)


if __name__ == "__main__":
    main()
