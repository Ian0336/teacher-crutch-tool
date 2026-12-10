"""Stage 3 — Do KG signals track difficulty? (intrinsic analysis, mostly no training)

Correlates every per-example KG signal against two difficulty references:
  (a) the gold hop label (free), and
  (b) optional: a small-model zero-shot difficulty proxy (--proxy): 1 - Hits@1 of
      Flan-T5-base on a sample of the pool.

Outputs Spearman tables, a correlation bar chart, per-hop boxplots of the top
signals, and results/analysis/findings.md. This cheaply validates that the
signals are meaningful before spending compute on the selection experiment.
"""
from __future__ import annotations

import argparse
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import config  # noqa: E402

EXCLUDE = {"qid", "topic_kind"}


def numeric_signals(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if c not in EXCLUDE and pd.api.types.is_numeric_dtype(df[c])]


def spearman_table(df: pd.DataFrame, target: str, signals: list[str]) -> pd.DataFrame:
    rows = []
    for c in signals:
        if c == target:
            continue
        rho, p = spearmanr(df[c], df[target], nan_policy="omit")
        rows.append({"signal": c, "rho": rho, "abs_rho": abs(rho), "p": p})
    return pd.DataFrame(rows).sort_values("abs_rho", ascending=False).reset_index(drop=True)


def add_model_proxy(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Attach zero-shot correctness (and difficulty=1-correct) for a sample."""
    from eval_metaqa import generate, load_model_tokenizer, score_one

    qa = {}
    with open(config.ALIGN_DIR / "aligned_train.jsonl", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            qa[a["qid"]] = (a["question"], a["answers"])

    sample = df.sample(n=min(n, len(df)), random_state=seed).copy()
    print(f"[analyze] zero-shot proxy on {len(sample)} questions...", file=sys.stderr)
    model, tok = load_model_tokenizer(config.SMALL_MODEL)
    questions = [qa[q][0] for q in sample["qid"]]
    preds = generate(model, tok, questions, batch_size=32)
    correct = [score_one(p, qa[q][1])["hit1"]
               for p, q in zip(preds, sample["qid"])]
    sample["zeroshot_correct"] = correct
    sample["difficulty"] = 1.0 - np.array(correct)
    return sample


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", action="store_true", help="also compute model difficulty proxy")
    ap.add_argument("--proxy-n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    config.ensure_dirs()
    df = pd.read_parquet(config.FEATURES_PATH)
    signals = numeric_signals(df)
    print(f"[analyze] {len(df)} examples, {len(signals)} numeric signals", file=sys.stderr)

    # (a) vs gold hop
    tbl_hop = spearman_table(df, "hop", signals)
    print("\n=== Spearman(signal, hop) ===")
    print(tbl_hop.to_string(index=False))

    # plot: correlation bar chart vs hop
    fig, ax = plt.subplots(figsize=(8, 5))
    t = tbl_hop[tbl_hop["signal"] != "hop"]
    ax.barh(t["signal"][::-1], t["rho"][::-1], color="#3a6ea5")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Spearman ρ with gold hop")
    ax.set_title("KG signal vs difficulty (hop)")
    fig.tight_layout()
    fig.savefig(config.ANALYSIS_DIR / "corr_vs_hop.png", dpi=130)
    plt.close(fig)

    # boxplots: top-4 signals by |rho| grouped by hop
    top = [s for s in tbl_hop["signal"].tolist() if s != "hop"][:4]
    fig, axes = plt.subplots(1, len(top), figsize=(4 * len(top), 4))
    for ax, sig in zip(np.atleast_1d(axes), top):
        data = [df[df["hop"] == h][sig].dropna().values for h in config.HOPS]
        ax.boxplot(data, tick_labels=[f"{h}-hop" for h in config.HOPS], showfliers=False)
        ax.set_title(sig)
    fig.suptitle("Top KG signals across hop levels")
    fig.tight_layout()
    fig.savefig(config.ANALYSIS_DIR / "signals_by_hop.png", dpi=130)
    plt.close(fig)

    tbl_diff = None
    if args.proxy:
        sample = add_model_proxy(df, args.proxy_n, args.seed)
        acc = sample["zeroshot_correct"].mean()
        print(f"\n[analyze] zero-shot Hits@1 on pool sample = {acc:.3f}", file=sys.stderr)
        tbl_diff = spearman_table(sample, "difficulty",
                                  [s for s in signals] + ["difficulty"])
        tbl_diff = tbl_diff[tbl_diff["signal"] != "difficulty"]
        print("\n=== Spearman(signal, model difficulty) ===")
        print(tbl_diff.to_string(index=False))
        fig, ax = plt.subplots(figsize=(8, 5))
        t2 = tbl_diff
        ax.barh(t2["signal"][::-1], t2["rho"][::-1], color="#0f8a7e")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("Spearman ρ with model difficulty (1 - Hits@1)")
        ax.set_title("KG signal vs model difficulty")
        fig.tight_layout()
        fig.savefig(config.ANALYSIS_DIR / "corr_vs_difficulty.png", dpi=130)
        plt.close(fig)

    # findings markdown
    lines = ["# Stage 3 — KG signal vs difficulty\n",
             f"Pool: {len(df)} questions, {len(signals)} signals.\n",
             "## Spearman ρ with gold hop\n",
             tbl_hop.to_markdown(index=False), ""]
    if tbl_diff is not None:
        lines += ["\n## Spearman ρ with model difficulty (zero-shot 1 - Hits@1)\n",
                  tbl_diff.to_markdown(index=False)]
    (config.ANALYSIS_DIR / "findings.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[analyze] wrote plots + findings to {config.ANALYSIS_DIR}", file=sys.stderr)


if __name__ == "__main__":
    main()
