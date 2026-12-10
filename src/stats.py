"""Paired-bootstrap significance for policy-vs-baseline comparisons.

compare.py reports mean ± std and a Δ that is always against `random [first]`,
which is misleading across target modes. This reads per-question scores from
each run's eval_detail.json, averages seeds per (model, policy-label), pairs
questions BY QID against the SAME-TARGET baseline, and bootstraps the mean
difference (95% CI). All runs share the same eval sample (seed=0), so pairing
is exact.

Baseline resolution (per policy label, e.g. "mcomposite_low [random]"):
  * matched policies (label starts with "m") -> "mrandom" + same target suffix,
    falling back to "random" + suffix if mrandom wasn't run;
  * everything else -> "random" + same target suffix.
  * --baseline LABEL overrides (compare everything against one explicit label).

  python src/stats.py --model Qwen3-8B
  python src/stats.py --model Qwen3-8B --runs-dir results/runs \
      --baseline 'random_clarifybad [clarify]' --only clarify
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import config
from compare import _policy_label

METRICS = ("hit1", "prec", "rec", "f1")


def _target_suffix(label: str) -> str:
    for target in ("all", "random", "expand", "clarify"):
        suffix = f" [{target}]"
        if suffix in label:
            return suffix
    return ""


def _lt_suffix(label: str) -> str:
    """LoRA-target bracket ([ltmlp]/[ltfull]); keeps auto-paired baselines within
    the same FT method (else lessons [ltmlp] would pair against attn-only random)."""
    for lt in (" [ltmlp]", " [ltfull]"):
        if lt in label:
            return lt
    return ""


def collect(runs_dir: Path, model_short: str) -> dict[str, dict[str, dict]]:
    """label -> qid -> {metric: mean over seeds}"""
    per_label: dict[str, list[dict]] = defaultdict(list)
    for d in sorted(runs_dir.glob(f"{model_short}__*")):
        det, meta_p = d / "eval_detail.json", d / "train_meta.json"
        if not det.exists() or not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        if meta.get("model", "").split("/")[-1] != model_short:
            continue
        per_label[_policy_label(meta)].append({q["qid"]: q for q in json.loads(det.read_text())})
    out = {}
    for label, seeds in per_label.items():
        qids = set(seeds[0])
        for s in seeds[1:]:
            qids &= set(s)
        rows = {}
        for q in qids:
            rec = {m: float(np.mean([s[q][m] for s in seeds])) for m in METRICS}
            rec["n_answers"] = seeds[0][q].get("n_answers")
            rec["hop"] = seeds[0][q].get("hop")
            rows[q] = rec
        out[label] = rows
    return out


def paired_bootstrap(pol: dict, base: dict, metric: str, n_boot: int, rng,
                     n_lo: int | None = None, n_hi: int | None = None,
                     hop: int | None = None) -> tuple:
    qids = sorted(set(pol) & set(base))
    if n_lo is not None or n_hi is not None or hop is not None:
        def _ok(q: str) -> bool:
            if hop is not None and pol[q].get("hop") != hop:
                return False
            if n_lo is None and n_hi is None:
                return True
            na = pol[q].get("n_answers")
            if na is None:
                return False
            return (n_lo is None or na >= n_lo) and (n_hi is None or na <= n_hi)
        qids = [q for q in qids if _ok(q)]
    if not qids:
        return float("nan"), float("nan"), float("nan"), 0
    d = np.array([pol[q][metric] - base[q][metric] for q in qids])
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return d.mean(), lo, hi, len(d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-8B", help="model_short (run-dir prefix)")
    ap.add_argument("--runs-dir", default=None, help="default: results/runs")
    ap.add_argument("--baseline", default=None,
                    help="explicit baseline label (default: auto, same-target [m]random)")
    ap.add_argument("--only", default=None, help="substring filter on policy labels")
    ap.add_argument("--min-nanswers", type=int, default=None,
                    help="restrict paired comparison to questions with n_answers >= N")
    ap.add_argument("--hop", type=int, default=None, choices=[1, 2, 3],
                    help="restrict paired comparison to questions of this hop (composition strata)")
    ap.add_argument("--bucket", action="store_true",
                    help="also print Δhit1 within each n_answers bucket (1 / 2-3 / 4-8 / 9+)")
    ap.add_argument("--out", default=None,
                    help="output md filename under runs-dir (default: comparison_stats.md)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir) if args.runs_dir else config.RUNS_DIR
    rng = np.random.default_rng(args.seed)
    data = collect(runs_dir, args.model)
    if not data:
        print(f"[stats] no eval_detail.json under {runs_dir} for {args.model}", file=sys.stderr)
        return
    print(f"[stats] {len(data)} policy-labels collected", file=sys.stderr)

    def resolve_baseline(label: str) -> str | None:
        if args.baseline:
            return args.baseline if args.baseline in data else None
        # carry ALL bracket suffixes (target/lr/epoch/lora-target) so the baseline
        # matches the policy's full recipe — else lr1e-05/e8 arms pair against the
        # wrong (default-recipe) baseline.
        i = label.find(" [")
        suffixes = label[i:] if i != -1 else ""
        name = label[:i] if i != -1 else label
        cands = ([f"mrandom{suffixes}", f"random{suffixes}"] if name.startswith("m")
                 else [f"random{suffixes}"])
        return next((c for c in cands if c in data and c != label), None)

    BUCKETS = [("n=1", 1, 1), ("n=2-3", 2, 3), ("n=4-8", 4, 8), ("n=9+", 9, None)]
    rows = []
    for label in sorted(data):
        if args.only and args.only not in label:
            continue
        base = resolve_baseline(label)
        if base is None or base == label:
            continue
        row = {"policy": label, "baseline": base}
        for m in ("hit1", "prec"):
            mean, lo, hi, n = paired_bootstrap(data[label], data[base], m, args.n_boot, rng,
                                               n_lo=args.min_nanswers, hop=args.hop)
            row[f"d_{m}"] = mean
            row[f"ci_{m}"] = (lo, hi)
            row["n"] = n
        if args.bucket:
            row["buckets"] = [
                (name, *paired_bootstrap(data[label], data[base], "hit1", args.n_boot, rng,
                                         n_lo=lo_b, n_hi=hi_b))
                for name, lo_b, hi_b in BUCKETS]
        rows.append(row)

    if not rows:
        print("[stats] nothing to compare (missing baselines?)", file=sys.stderr)
        return
    flt = (f", n_answers>={args.min_nanswers}" if args.min_nanswers else "") \
        + (f", hop={args.hop}" if args.hop else "")
    md = [f"# Paired-bootstrap Δ vs same-target baseline ({args.model}, "
          f"{args.n_boot} resamples, 95% CI{flt})\n",
          "| policy | baseline | ΔHits@1 [95% CI] | ΔPrecision [95% CI] | n | sig |",
          "|---|---|---|---|---|---|"]
    print(f"\n=== {args.model}: paired Δ vs same-target baseline{flt} ===")
    _key = lambda r: (-r["d_hit1"] if r["d_hit1"] == r["d_hit1"] else float("inf"))
    for r in sorted(rows, key=_key):
        sig = "✓" if (r["ci_hit1"][0] > 0 or r["ci_hit1"][1] < 0) else ""
        line = (f"{r['policy']:42s} vs {r['baseline']:22s} "
                f"Δhit1 {r['d_hit1']:+.4f} [{r['ci_hit1'][0]:+.4f},{r['ci_hit1'][1]:+.4f}]"
                f"  Δprec {r['d_prec']:+.4f} [{r['ci_prec'][0]:+.4f},{r['ci_prec'][1]:+.4f}] {sig}")
        print(line)
        md.append(f"| `{r['policy']}` | `{r['baseline']}` | "
                  f"{r['d_hit1']:+.4f} [{r['ci_hit1'][0]:+.4f}, {r['ci_hit1'][1]:+.4f}] | "
                  f"{r['d_prec']:+.4f} [{r['ci_prec'][0]:+.4f}, {r['ci_prec'][1]:+.4f}] | "
                  f"{r['n']} | {sig} |")
    if args.bucket:
        print("\n=== per-n_answers-bucket Δhit1 vs same-target baseline ===")
        md.append("\n## Per-n_answers-bucket Δhit1\n")
        for r in rows:
            print(f"\n{r['policy']} vs {r['baseline']}:")
            md.append(f"\n**{r['policy']}** vs `{r['baseline']}`:\n")
            for name, mean, lo, hi, n in r["buckets"]:
                bsig = "✓" if (lo > 0 or hi < 0) else ""
                print(f"  {name:6s} Δhit1 {mean:+.4f} [{lo:+.4f},{hi:+.4f}] n={n} {bsig}")
                md.append(f"- {name}: Δhit1 {mean:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={n}) {bsig}")
    out = runs_dir / (args.out or "comparison_stats.md")
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[stats] wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
