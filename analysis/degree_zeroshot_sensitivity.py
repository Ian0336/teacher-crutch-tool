"""Degree / zero-shot sensitivity of the full-KG 2-hop gain (exploratory; saved predictions and the MetaQA dataset files).

Population: all 600 hop-2 evaluation questions. Arms: fullkg vs the epoch-matched random [expand]
baseline, Qwen3-8B, 3 training seeds. Degree proxy: median KG degree of the gold answers.
Subsets: base-model zero-shot errors; excluding the top 10% / top 25% of the degree proxy (keep
<= cutoff, ties kept); and their intersections. No cutoff is selected post hoc: all are reported.

Two intervals are printed for each subset: the one from the earlier script (20,000
resamples drawn as 40 x 500 with generator seed 20261027; reproduces that script's output) and the
repository-wide default (10,000 resamples, seed 0).

  PYTHONPATH=src python analysis/degree_zeroshot_sensitivity.py
"""
from __future__ import annotations

import sys

import numpy as np

from common import ROOT, RUNS, boot, dump, read_json, rel

sys.path.insert(0, str(ROOT / "src"))
from eval_metaqa import sample_eval_set  # noqa: E402
from load_metaqa import load_graph  # noqa: E402


def main() -> None:
    rows = sorted([r for r in sample_eval_set(600, seed=0) if r["hop"] == 2], key=lambda r: r["qid"])
    qids = [r["qid"] for r in rows]
    g = load_graph()
    degree = np.array([np.median([g.degree(a) for a in r["answers"] if a in g]) if any(a in g for a in r["answers"]) else np.nan
                       for r in rows])
    zero = {r["qid"]: r for r in read_json(RUNS / "eval_zeroshot_Qwen3-8B_detail.json")}
    z = np.array([zero[q]["hit1"] for q in qids])
    arms = {}
    for arm in ("e3", "fullkg"):
        per = []
        for s in range(3):
            dd = {r["qid"]: r for r in read_json(RUNS / f"Qwen3-8B__random_{arm}_texpand_seed{s}" / "eval_detail.json")}
            per.append([dd[q]["hit1"] for q in qids])
        arms[arm] = np.array(per)
    base, full = arms["e3"], arms["fullkg"]
    valid = np.isfinite(degree)
    q75, q90 = np.quantile(degree[valid], [.75, .9])
    groups = {"all": np.ones(len(qids), dtype=bool), "zero_shot_wrong": z == 0,
              "exclude_top10_degree": valid & (degree <= q90), "exclude_top25_degree": valid & (degree <= q75),
              "zero_shot_wrong_exclude_top10_degree": (z == 0) & valid & (degree <= q90),
              "zero_shot_wrong_exclude_top25_degree": (z == 0) & valid & (degree <= q75)}
    out = {"degree_missing_questions": int((~valid).sum()), "degree_cutoffs": {"p75": float(q75), "p90": float(q90)}, "groups": {}}
    print(f"degree cutoffs p75 {q75:.0f} p90 {q90:.0f}; questions without degree {out['degree_missing_questions']}")
    for name, mask in groups.items():
        b, f = base[:, mask], full[:, mask]
        diff = (f - b).mean(axis=0)
        rng = np.random.default_rng(20261027)
        bs = np.concatenate([diff[rng.integers(0, len(diff), (500, len(diff)))].mean(axis=1) for _ in range(40)])
        ci_orig = np.quantile(bs, [.025, .975]).tolist()
        (lo, hi), = boot(diff)
        wrong, right = int((b == 0).sum()), int((b == 1).sum())
        corr, reg = int(((b == 0) & (f == 1)).sum()), int(((b == 1) & (f == 0)).sum())
        out["groups"][name] = {"n_questions": int(mask.sum()), "base_hit1": float(b.mean()), "full_hit1": float(f.mean()),
                               "net_delta": float(diff.mean()), "ci95_earlier_script": ci_orig, "ci95": [lo, hi],
                               "corrected_pairs": corr, "baseline_wrong_pairs": wrong, "regressed_pairs": reg,
                               "baseline_right_pairs": right, "per_seed_delta": (f - b).mean(axis=1).tolist()}
        print(f"{name:38s} n={int(mask.sum()):3d} delta {diff.mean():+.4f} earlier-script CI [{ci_orig[0]:+.4f},{ci_orig[1]:+.4f}] "
              f"| 10k CI [{lo:+.4f},{hi:+.4f}] | corrected {corr}/{wrong} regressed {reg}/{right}")
    p = dump("degree_zeroshot_sensitivity", out)
    print(f"\n[wrote] {rel(p)}")


if __name__ == "__main__":
    main()
