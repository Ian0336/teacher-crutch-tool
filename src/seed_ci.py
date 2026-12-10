"""Per-seed paired-bootstrap CIs for the load-bearing contrasts (Table 6 of the paper).

stats.py averages per-question scores over seeds before pairing, so it yields ONE
CI per contrast. Table 6 of the paper instead reports
each contrast per individual training seed, with point estimates only. This module
attaches a 95% paired-bootstrap CI to every one of those cells.

Nothing is retrained or re-evaluated: every cell is a post-hoc resample of the
per-question scores already stored in each run's eval_detail.json. All arms share
the same eval sample (eval seed 0), so pairing by qid is exact, and the pairing is
WITHIN seed (arm seed s vs baseline seed s) to match the table's semantics.

Baselines below were recovered by reproducing the published point estimates to
<1e-3. Note the two epoch
regimes on Qwen: the 3-epoch arms (lessonsfull/fullkg/split) pair against
`random_e3_texpand`, not the default-epoch `random_texpand`.

  python src/seed_ci.py                     # md table -> results/runs/seed_ci.md
  python src/seed_ci.py --latex             # also print LaTeX rows for Table 6
  python src/seed_ci.py --n-boot 100000     # tighter bootstrap resolution
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import config

# label, metric, arm-dir, baseline-dir, run-root, n_seeds, published point estimates
RUNS = "results/runs"
MQ = "results/executor_runs"
WQ = "results/webqsp_executor_runs"

CONTRASTS = [
    # --- SFT arms (Hits@1), Qwen3-8B: 3 seeds ---------------------------------
    ("split harm (Qwen)", "hit1", RUNS,
     "Qwen3-8B__random_split_seed{s}", "Qwen3-8B__random_e3_texpand_seed{s}",
     3, [-0.113, -0.097, -0.088]),
    ("clarify harm (Qwen)", "hit1", RUNS,
     "Qwen3-8B__random_clarify_tclarify_seed{s}", "Qwen3-8B__random_tall_seed{s}",
     3, [-0.048, -0.052, -0.061]),
    ("lessonsfull gain (Qwen)", "hit1", RUNS,
     "Qwen3-8B__random_lessonsfull_texpand_seed{s}", "Qwen3-8B__random_e3_texpand_seed{s}",
     3, [+0.011, +0.026, +0.022]),
    ("fullkg gain (Qwen)", "hit1", RUNS,
     "Qwen3-8B__random_fullkg_texpand_seed{s}", "Qwen3-8B__random_e3_texpand_seed{s}",
     3, [+0.056, +0.051, +0.073]),
    # --- SFT arms (Hits@1), Llama-3.1-8B: 2 seeds -----------------------------
    ("split harm (Llama)", "hit1", RUNS,
     "Llama-3.1-8B-Instruct__random_split_seed{s}",
     "Llama-3.1-8B-Instruct__random_texpand_seed{s}", 2, [-0.112, -0.076]),
    ("clarify harm (Llama)", "hit1", RUNS,
     "Llama-3.1-8B-Instruct__random_clarify_tclarify_seed{s}",
     "Llama-3.1-8B-Instruct__random_tall_seed{s}", 2, [-0.116, -0.130]),
    ("lessonsfull gain (Llama)", "hit1", RUNS,
     "Llama-3.1-8B-Instruct__random_lessonsfull_texpand_seed{s}",
     "Llama-3.1-8B-Instruct__random_texpand_seed{s}", 2, [+0.030, +0.031]),
    ("fullkg gain (Llama)", "hit1", RUNS,
     "Llama-3.1-8B-Instruct__random_fullkg_texpand_seed{s}",
     "Llama-3.1-8B-Instruct__random_texpand_seed{s}", 2, [+0.103, +0.114]),
    # --- grounding twin (set-F1), default threshold -----------------------
    ("B-C ungrounded (MetaQA)", "f1", MQ,
     "twin_trainEV_testNOEV_seed{s}", "twin_trainNOEV_testNOEV_seed{s}",
     2, [-0.051, -0.042]),
    ("A-D grounded (MetaQA)", "f1", MQ,
     "twin_trainEV_testEV_seed{s}", "twin_trainNOEV_testEV_seed{s}",
     2, [+0.189, +0.208]),
    ("B-C ungrounded (WebQSP)", "f1", WQ,
     "wq_twin_trainEV_testNOEV_seed{s}", "wq_twin_trainNOEV_testNOEV_seed{s}",
     2, [-0.032, -0.024]),
    ("A-D grounded (WebQSP)", "f1", WQ,
     "wq_twin_trainEV_testEV_seed{s}", "wq_twin_trainNOEV_testEV_seed{s}",
     2, [+0.084, +0.082]),
]

TOL = 1e-3  # published estimates are rounded to 3 decimals


def per_question(run_dir: Path, metric: str) -> dict[str, float]:
    return {q["qid"]: float(q[metric])
            for q in json.loads((run_dir / "eval_detail.json").read_text())}


def paired_bootstrap(pol: dict, base: dict, n_boot: int, rng) -> tuple:
    """Mean paired difference + percentile 95% CI, resampling questions."""
    qids = sorted(set(pol) & set(base))
    d = np.array([pol[q] - base[q] for q in qids])
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return d.mean(), lo, hi, len(d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="repo root (default: config.ROOT)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed")
    ap.add_argument("--out", default=None,
                    help="markdown out (default: results/runs/seed_ci.md)")
    ap.add_argument("--latex", action="store_true", help="also print LaTeX rows for Table 6")
    ap.add_argument("--latex-compact", action="store_true",
                    help="LaTeX rows as point +/- CI half-width (still too wide for 1 column)")
    ap.add_argument("--latex-halfwidth", action="store_true",
                    help="LaTeX rows keeping the published point estimates and appending ONE "
                         "column with the row's max CI half-width (fits a single column)")
    args = ap.parse_args()

    root = Path(args.root) if args.root else config.ROOT
    rng = np.random.default_rng(args.seed)
    max_seeds = max(c[5] for c in CONTRASTS)

    rows, drift = [], []
    for label, metric, run_root, arm_pat, base_pat, nseed, published in CONTRASTS:
        cells = []
        for s in range(nseed):
            arm_d = root / run_root / arm_pat.format(s=s)
            base_d = root / run_root / base_pat.format(s=s)
            for d in (arm_d, base_d):
                if not (d / "eval_detail.json").exists():
                    print(f"[seed_ci] MISSING {d}", file=sys.stderr)
                    sys.exit(1)
            mean, lo, hi, n = paired_bootstrap(
                per_question(arm_d, metric), per_question(base_d, metric),
                args.n_boot, rng)
            cells.append({"mean": mean, "lo": lo, "hi": hi, "n": n,
                          "sig": lo > 0 or hi < 0})
            if abs(mean - published[s]) > TOL:
                drift.append(f"{label} seed{s}: recomputed {mean:+.4f} "
                             f"vs published {published[s]:+.3f}")
        rows.append({"label": label, "metric": metric, "cells": cells})

    hdr = " | ".join(f"seed {s}" for s in range(max_seeds))
    md = [f"# Per-seed paired-bootstrap CIs for Table 6 "
          f"({args.n_boot} resamples, 95% CI, pairing within seed)\n",
          "Hits@1 for the SFT arms; set-F1 (default threshold) for the "
          "grounding-twin rows. `*` = 95% CI excludes 0.\n",
          f"| contrast (same-seed pairing) | {hdr} |",
          "|---" * (max_seeds + 1) + "|"]
    print(f"\n=== per-seed Δ [95% CI] ({args.n_boot} resamples) ===")
    for r in rows:
        cs = []
        for c in r["cells"]:
            cs.append(f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"
                      f"{' *' if c['sig'] else ''}")
        cs += ["---"] * (max_seeds - len(r["cells"]))
        print(f"{r['label']:26s} " + "  ".join(f"{c:32s}" for c in cs))
        md.append(f"| {r['label']} | " + " | ".join(cs) + " |")

    n_cells = sum(len(r["cells"]) for r in rows)
    n_sig = sum(c["sig"] for r in rows for c in r["cells"])
    md.append(f"\n{n_sig}/{n_cells} per-seed cells have a 95% CI excluding 0.")
    print(f"\n{n_sig}/{n_cells} cells significant at 95%")

    if drift:
        md.append("\n## Point-estimate drift vs published table\n")
        print("\n[seed_ci] DRIFT vs published point estimates:", file=sys.stderr)
        for d in drift:
            md.append(f"- {d}")
            print(f"  {d}", file=sys.stderr)
    else:
        md.append("\nAll point estimates reproduce the published table within "
                  f"{TOL} (rounding).")
        print(f"[seed_ci] all {n_cells} point estimates reproduce the published table",
              file=sys.stderr)

    def tex_name(label: str) -> str:
        for arm in ("split", "clarify", "lessonsfull", "fullkg"):
            label = label.replace(f"{arm} ", f"\\arm{{{arm}}} ")
        return label.replace("B-C", "$B{-}C$").replace("A-D", "$A{-}D$")

    chk = r" \checkmark"
    if args.latex:
        tex = ["", "% --- Table 6 rows, full CI (needs table* / two-column width) ---"]
        for r in rows:
            cs = [f"${c['mean']:+.3f}$ \\ci{{${c['lo']:+.3f}$}}{{${c['hi']:+.3f}$}}"
                  + (chk if c["sig"] else "") for c in r["cells"]]
            cs += ["---"] * (max_seeds - len(r["cells"]))
            tex.append(f"{tex_name(r['label'])} & " + " & ".join(cs) + r" \\")
        print("\n".join(tex))
        md.append("\n## LaTeX rows (full CI)\n\n```tex\n" + "\n".join(tex[2:]) + "\n```")

    if args.latex_compact:
        tex = ["", "% --- Table 6 rows, point +/- CI half-width (single column) ---"]
        for r in rows:
            cs = [f"${c['mean']:+.3f}{{\\pm}}{(c['hi'] - c['lo']) / 2:.3f}$"
                  + (chk if c["sig"] else "") for c in r["cells"]]
            cs += ["---"] * (max_seeds - len(r["cells"]))
            tex.append(f"{tex_name(r['label'])} & " + " & ".join(cs) + r" \\")
        print("\n".join(tex))
        md.append("\n## LaTeX rows (compact ±)\n\n```tex\n" + "\n".join(tex[2:]) + "\n```")

    if args.latex_halfwidth:
        tex = ["", "% --- Table 6 rows + one max-CI-half-width column (single column) ---"]
        spreads = []
        for r in rows:
            hw = [(c["hi"] - c["lo"]) / 2 for c in r["cells"]]
            spreads.append(max(hw) - min(hw))
            cs = [f"${c['mean']:+.3f}$" + (chk if c["sig"] else "") for c in r["cells"]]
            cs += ["---"] * (max_seeds - len(r["cells"]))
            tex.append(f"{tex_name(r['label'])} & " + " & ".join(cs)
                       + f" & ${{\\pm}}{max(hw):.3f}$" + r" \\")
        tex.append(f"% max within-row spread of the half-width: {max(spreads):.4f}")
        print("\n".join(tex))
        md.append("\n## LaTeX rows (+max CI half-width column)\n\n```tex\n"
                  + "\n".join(tex[2:]) + "\n```")

    out = Path(args.out) if args.out else root / RUNS / "seed_ci.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[seed_ci] wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
