"""Seed-level view of the full-KG gain per hop (appendix S11.1): arm seed s minus baseline seed s
on the hop's 600 questions, mean, SD (ddof=1) and the seed-level t interval (df = 2).

  python analysis/fullkg_hop_seed.py
"""
from __future__ import annotations

import numpy as np

from common import RUNS, detail, dump

T975_DF2 = 4.303


def main() -> None:
    out = {}
    for hop in (1, 2, 3):
        ds = []
        for s in (0, 1, 2):
            a = {r["qid"]: float(r["hit1"]) for r in detail(RUNS / f"Qwen3-8B__random_fullkg_texpand_seed{s}") if int(r["hop"]) == hop}
            b = {r["qid"]: float(r["hit1"]) for r in detail(RUNS / f"Qwen3-8B__random_e3_texpand_seed{s}") if int(r["hop"]) == hop}
            ds.append(float(np.mean([a[q] - b[q] for q in a])))
        m, sd = float(np.mean(ds)), float(np.std(ds, ddof=1))
        hw = T975_DF2 * sd / np.sqrt(3)
        out[f"hop{hop}"] = {"per_seed": ds, "mean": m, "sd": sd, "t_ci95": [m - hw, m + hw], "t_excludes_zero": bool((m - hw) * (m + hw) > 0), "n_questions": len(a)}
        print(f"fullkg hop-{hop}: per seed " + " / ".join(f"{d:+.4f}" for d in ds) + f" | mean {m:+.4f} SD {sd:.4f} t [{m - hw:+.4f},{m + hw:+.4f}]")
    dump("fullkg_hop_seed", out)


if __name__ == "__main__":
    main()
