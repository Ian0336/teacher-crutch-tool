"""Aggregate eval results across models, policies + seeds.

Reads results/runs/<tag>/eval.json (+ train_meta.json) and produces, PER MODEL:
  * a printed table (policy x hop Hits@1, mean +/- std over seeds) + Δ vs random,
  * results/runs/comparison.md (all models),
  * results/runs/comparison.png (grouped bars: policy x model, overall Hits@1).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402


def _policy_label(meta: dict) -> str:
    """Fold non-default tuning knobs into the policy label so sweep runs
    (target / budget / lr) stay distinct rows instead of being averaged."""
    policy = meta["policy"]
    target = meta.get("target", "first")
    if target != "first":
        policy = f"{policy} [{target}]"
    if meta.get("max_examples"):
        policy = f"{policy} [n{meta['max_examples']}]"
    if meta.get("lr_explicit"):
        policy = f"{policy} [lr{meta.get('lr'):g}]"
    if abs(meta.get("epochs", 3.0) - 3.0) > 1e-9:
        policy = f"{policy} [e{meta.get('epochs'):g}]"
    if meta.get("lesson_weight", 1.0) != 1.0:
        policy = f"{policy} [lw{meta.get('lesson_weight'):g}]"
    if meta.get("lesson_pre_epochs", 0.0) > 0:
        policy = f"{policy} [pre{meta.get('lesson_pre_epochs'):g}]"
    lt = meta.get("lora_target", "attn")          # attn (default) trains q/k/v/o LoRA only
    if lt != "attn":                               # attn+mlp unfreezes FFN; full = full-param FT
        policy = f"{policy} [{'ltmlp' if lt == 'attn+mlp' else 'ltfull'}]"
    return policy


def collect(metric_key: str = "hit1") -> pd.DataFrame:
    rows = []
    # 1) fine-tuned runs: results/runs/<model>__<policy>_seed<n>/{eval.json,train_meta.json}
    for run_dir in sorted(config.RUNS_DIR.glob("*/")):
        ev = run_dir / "eval.json"
        if not ev.exists():
            continue
        metrics = json.loads(ev.read_text())["metrics"]
        if metric_key not in metrics.get("overall", {}):
            continue                         # run pre-dates this metric (re-eval to add it)
        meta_path = run_dir / "train_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            model = meta.get("model", "?").split("/")[-1]
            policy, seed = _policy_label(meta), meta["seed"]
        else:
            tag = run_dir.name
            model = "?"
            policy, _, seed = tag.rpartition("_seed")
            seed = int(seed) if seed.isdigit() else 0
        rows.append(_row(model, policy, seed, metrics, metric_key))

    # 2) zero-shot (no fine-tuning) baselines: top-level results/runs/eval_zeroshot_<model>.json
    #    (written by `python src/eval_metaqa.py --model <m>`, i.e. no --run)
    for ev in sorted(config.RUNS_DIR.glob("eval_zeroshot_*.json")):
        if ev.name.endswith("_detail.json"):    # skip the per-question detail dumps
            continue
        data = json.loads(ev.read_text())
        if not isinstance(data, dict) or metric_key not in data.get("metrics", {}).get("overall", {}):
            continue
        tag = data.get("tag", ev.stem.replace("eval_", ""))
        model = tag[len("zeroshot_"):] if tag.startswith("zeroshot_") \
            else ev.stem.replace("eval_zeroshot_", "")
        rows.append(_row(model, "zeroshot (no ft)", 0, data["metrics"], metric_key))

    return pd.DataFrame(rows)


def _row(model: str, policy: str, seed, metrics: dict, metric_key: str) -> dict:
    row = {"model": model, "policy": policy, "seed": seed,
           "overall": metrics["overall"][metric_key]}
    for h, d in metrics["by_hop"].items():
        row[f"hop{h}"] = d[metric_key]
    return row


def _fmt(agg, metric_cols):
    return pd.DataFrame({
        "n_seeds": agg[("overall", "count")].astype(int),
        **{c: agg[(c, "mean")].round(4).astype(str) + " ± "
              + agg[(c, "std")].fillna(0).round(4).astype(str)
           for c in metric_cols}})


def process_metric(metric_key: str, display_name: str) -> None:
    df = collect(metric_key)
    if df.empty:
        print(f"[compare] no eval.json found for {metric_key} yet.", file=sys.stderr)
        return

    metric_cols = [c for c in df.columns if c == "overall" or c.startswith("hop")]
    md_parts = [f"# Selection-policy comparison — {config.RUNS_DIR.name} ({display_name})\n"]
    models = sorted(df["model"].unique())

    plot_data = {}  # model -> (policies, means)
    for model in models:
        sub = df[df["model"] == model]
        agg = sub.groupby("policy")[metric_cols].agg(["mean", "std", "count"])
        
        # Sort logic: random first, then by overall mean descending, zeroshot last
        def sort_key(p):
            if p == "zeroshot (no ft)": return 2, 0
            if p == "random": return 0, 0
            return 1, -agg.loc[p, ("overall", "mean")]
            
        order = sorted(agg.index, key=sort_key)
        agg = agg.loc[order]
        disp = _fmt(agg, metric_cols)
        base = agg.loc["random", ("overall", "mean")] if "random" in agg.index else np.nan

        print(f"\n=== {model} — {display_name} by policy (mean over seeds) ===")
        print(disp.to_string())
        if not np.isnan(base):
            print(f"random baseline overall = {base:.4f}")
            for p in order:
                if p not in ("random", "zeroshot (no ft)"):
                    print(f"  {p:>22}: Δ = {agg.loc[p, ('overall','mean')] - base:+.4f}")

        md_parts += [f"\n## {model}\n", disp.to_markdown(), ""]
        if not np.isnan(base):
            md_parts.append(f"\nrandom baseline overall = **{base:.4f}**\n")
            for p in order:
                if p not in ("random", "zeroshot (no ft)"):
                    md_parts.append(f"- `{p}`: Δ = **{agg.loc[p, ('overall','mean')] - base:+.4f}**")
        plot_data[model] = (order, [agg.loc[p, ("overall", "mean")] for p in order],
                            [np.nan_to_num(agg.loc[p, ("overall", "std")]) for p in order])

    md_filename = f"comparison_{metric_key}.md" if metric_key != "hit1" else "comparison.md"
    (config.RUNS_DIR / md_filename).write_text("\n".join(md_parts), encoding="utf-8")

    # grouped bar chart
    all_policies = sorted({p for m in models for p in plot_data[m][0]},
                          key=lambda p: (2 if p=="zeroshot (no ft)" else 0 if p=="random" else 1, p))
    x = np.arange(len(all_policies))
    w = 0.8 / max(1, len(models))
    fig, ax = plt.subplots(figsize=(max(9, 1.2 * len(all_policies)), 5))
    for i, model in enumerate(models):
        order, means, stds = plot_data[model]
        mmap = dict(zip(order, means)); smap = dict(zip(order, stds))
        ax.bar(x + i * w, [mmap.get(p, 0) for p in all_policies], w,
               yerr=[smap.get(p, 0) for p in all_policies], capsize=3, label=model)
    ax.set_xticks(x + w * (len(models) - 1) / 2)
    ax.set_xticklabels(all_policies, rotation=30, ha="right")
    ax.set_ylabel(f"MetaQA test {display_name}")
    ax.set_title(f"KG-signal selection vs SFT accuracy ({display_name})")
    ax.legend()
    fig.tight_layout()
    png_filename = f"comparison_{metric_key}.png" if metric_key != "hit1" else "comparison.png"
    fig.savefig(config.RUNS_DIR / png_filename, dpi=130)
    plt.close(fig)
    print(f"\n[compare] wrote {config.RUNS_DIR/md_filename} + {png_filename}", file=sys.stderr)


NCARD_BUCKETS = [(1, 1, "n=1"), (2, 3, "n=2-3"), (4, 8, "n=4-8"), (9, 10**12, "n=9+")]


def _ncard_bucket(n: int) -> str:
    for lo, hi, lab in NCARD_BUCKETS:
        if lo <= n <= hi:
            return lab
    return NCARD_BUCKETS[-1][2]


def bucket_report(metric_key: str = "hit1", display_name: str = "Hits@1") -> None:
    """Per-policy accuracy bucketed by GOLD answer-set size (n_answers).

    Reads results/runs/<run>/eval_detail.json (written by reeval.py / sft_train).
    Answers 'does training on high-n_answers data hurt specifically on
    high-n_answers test questions?'. The eval set is identical across runs, so
    bucket sizes (printed once) are constant."""
    labels = [b[2] for b in NCARD_BUCKETS]
    rows, bucket_n = [], None
    for run_dir in sorted(config.RUNS_DIR.glob("*/")):
        det, meta_p = run_dir / "eval_detail.json", run_dir / "train_meta.json"
        if not det.exists() or not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        detail = json.loads(det.read_text())
        agg = defaultdict(lambda: {"sum": 0.0, "n": 0})
        for q in detail:
            if metric_key not in q:
                continue
            b = _ncard_bucket(int(q.get("n_answers", 1)))
            agg[b]["sum"] += q[metric_key]; agg[b]["n"] += 1
        if bucket_n is None:                 # eval set is shared → counts are constant
            bucket_n = {b: agg[b]["n"] for b in labels}
        row = {"model": meta.get("model", "?").split("/")[-1], "policy": _policy_label(meta)}
        for b in labels:
            row[b] = round(agg[b]["sum"] / agg[b]["n"], 4) if agg[b]["n"] else float("nan")
        rows.append(row)
    if not rows:
        print("[compare] no eval_detail.json found — run `python src/reeval.py --model ...` first.",
              file=sys.stderr)
        return

    df = pd.DataFrame(rows)
    md = [f"# MetaQA {display_name} by gold answer-set size (n_answers)\n",
          f"eval-set questions per bucket: {bucket_n}\n"]
    for model in sorted(df["model"].unique()):
        sub = df[df["model"] == model].drop(columns="model").sort_values(
            labels[-1], ascending=False)            # worst-on-largest-bucket first
        print(f"\n=== {model} — {display_name} by answer-set size (n per bucket: {bucket_n}) ===")
        print(sub.to_string(index=False))
        md += [f"\n## {model}\n", sub.to_markdown(index=False), ""]
    fn = "comparison_buckets.md" if metric_key == "hit1" else f"comparison_buckets_{metric_key}.md"
    (config.RUNS_DIR / fn).write_text("\n".join(md), encoding="utf-8")
    print(f"\n[compare] wrote {config.RUNS_DIR / fn}", file=sys.stderr)


def main() -> None:
    for key, name in [("hit1", "Hits@1"), ("f1", "Entity-F1"),
                      ("prec", "Precision"), ("rec", "Recall"), ("any_hit", "Any-Hit")]:
        process_metric(key, name)
    bucket_report("hit1", "Hits@1")
    bucket_report("f1", "Entity-F1")


if __name__ == "__main__":
    main()
