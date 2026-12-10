"""Rows of the S1.3 metric-artifact table with the seeds and the learning rate of each row.

Seeds 0-1 of `random` [first] were trained with lr 2e-4, everything else in the table with 1e-4
(train_meta.json; recipe_lr_audit.py). The table therefore prints the two-seed rows of the
submitted version and, separately, the seed-2 rows, for which both targets share lr 1e-4.
The zero-shot row is the untrained Qwen3-8B on the same 1,800 evaluation questions.

  python analysis/metric_artifact_table.py
"""
from __future__ import annotations

import numpy as np

from common import RUNS, detail, dump, read_json

ARMS = {"random [first]": "random", "random [all]": "random_tall", "composite_high_strat [all]": "composite_high_strat_tall"}
KEYS = ("hit1", "prec", "rec", "f1")


def row(tag, seeds):
    ds = [detail(RUNS / f"Qwen3-8B__{tag}_seed{s}") for s in seeds]
    lrs = sorted({read_json(RUNS / f"Qwen3-8B__{tag}_seed{s}" / "train_meta.json")["lr"] for s in seeds})
    out = {k: float(np.mean([np.mean([float(r[k]) for r in d]) for d in ds])) for k in KEYS}
    out |= {"seeds": list(seeds), "lr": lrs}
    return out


def main() -> None:
    out = {"rows": {}}
    for name, tag in ARMS.items():
        for seeds in ((0, 1), (2,), (0, 1, 2)):
            out["rows"][f"{name} | seeds {','.join(map(str, seeds))}"] = row(tag, seeds)
    zs = read_json(RUNS / "eval_zeroshot_Qwen3-8B_detail.json")
    out["rows"]["zero-shot (untrained)"] = {k: float(np.mean([float(r[k]) for r in zs])) for k in KEYS} | {"n": len(zs)}
    for k, v in out["rows"].items():
        print(f"{k:42s} " + "  ".join(f"{m} {v[m]:.4f}" for m in KEYS) + (f"  lr {v['lr']}" if "lr" in v else ""))
    # largest recall among the fine-tuned single-output (first-target) policies, for the zero-shot comparison
    best = (None, 0.0)
    for d in sorted(RUNS.glob("Qwen3-8B__*_seed0")):
        tag = d.name[len("Qwen3-8B__"):-len("_seed0")]
        meta = d / "train_meta.json"
        if not meta.exists() or read_json(meta).get("target") != "first":
            continue
        seeds = [s for s in (0, 1, 2) if (RUNS / f"Qwen3-8B__{tag}_seed{s}" / "eval.json").exists()]
        rec = float(np.mean([read_json(RUNS / f"Qwen3-8B__{tag}_seed{s}" / "eval.json")["metrics"]["overall"]["rec"] for s in seeds]))
        if rec > best[1]:
            best = (tag, rec)
    out["largest_recall_among_first_target_policies"] = {"policy": best[0], "recall": best[1]}
    print("largest recall among first-target policies:", best)
    dump("metric_artifact_table", out)


if __name__ == "__main__":
    main()
