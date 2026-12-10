"""Learning rate recorded for every Qwen3-8B / Llama run (appendix S10, S1), from train_meta.json.

The main recipe is lr 1e-4. Runs trained before 2026-06-06 used the then-default 2e-4. This script
lists the runs whose recorded lr is not 1e-4 and re-derives the S1.3 first->all comparison on the
one seed (seed 2) for which both arms were trained with lr 1e-4.

  python analysis/recipe_lr_audit.py
"""
from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np

from common import ROOT, RS, RUNS, contrast, dump, per_q, read_json


def scan(root, models=("Qwen3-8B", "Llama-3.1-8B-Instruct")):
    by_arm = defaultdict(dict)
    for d in sorted(root.iterdir()):
        m = re.match(r"^(%s)__(.+)_seed(\d+)$" % "|".join(models), d.name)
        if not m or not (d / "train_meta.json").exists():
            continue
        meta = read_json(d / "train_meta.json")
        by_arm[(m.group(1), m.group(2))][int(m.group(3))] = {"lr": meta.get("lr"), "lr_explicit": meta.get("lr_explicit"), "epochs": meta.get("epochs")}
    return by_arm


def main() -> None:
    out = {"runs_scanned": 0, "lr_counts": {}, "arms_with_lr_2e-4": {}}
    for label, root in (("metaqa", RUNS), ("webqsp", RS / "webqsp_runs")):
        by_arm = scan(root)
        n = sum(len(v) for v in by_arm.values())
        counts = defaultdict(int)
        odd = {}
        for (model, arm), seeds in by_arm.items():
            for s, meta in seeds.items():
                counts[str(meta["lr"])] += 1
            if any(abs((meta["lr"] or 0) - 1e-4) > 1e-12 for meta in seeds.values()) and "_lr" not in arm:
                odd[f"{model}__{arm}"] = {str(s): meta["lr"] for s, meta in sorted(seeds.items())}
        out["runs_scanned"] += n
        out.setdefault("runs_by_dataset", {})[label] = n
        out["lr_counts"][label] = dict(counts)
        out["arms_with_lr_2e-4"][label] = odd
        print(f"[{label}] runs with train_meta.json: {n}; lr counts {dict(counts)}; arms with a non-1e-4 seed (explicit-lr arms excluded): {len(odd)}")
        for k, v in odd.items():
            print("    ", k, v)

    # ---- S1.3 comparison on seed 2 only (both arms at lr 1e-4) ---------------------------------
    first, allt = [RUNS / "Qwen3-8B__random_seed2"], [RUNS / "Qwen3-8B__random_tall_seed2"]
    cmp2 = {}
    for mkey in ("hit1", "prec", "rec", "f1"):
        c = contrast(per_q(allt, mkey), per_q(first, mkey))
        cmp2[mkey] = {"first": c["b_mean"], "all": c["a_mean"], "delta": c["mean"], "ci95": c["ci95"]}
    cmp2["f1_relative_change"] = cmp2["f1"]["all"] / cmp2["f1"]["first"] - 1
    out["s1_3_seed2_only"] = cmp2
    print("[S1.3, seed 2 only] " + " | ".join(f"{k} {v['first']:.4f} -> {v['all']:.4f} ({v['delta']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}])" for k, v in cmp2.items() if isinstance(v, dict))
          + f" | set-F1 relative change {100 * cmp2['f1_relative_change']:+.1f}%")
    out["s1_3_lr_of_table_runs"] = {a: {str(s): read_json(RUNS / f"Qwen3-8B__{a}_seed{s}" / "train_meta.json")["lr"] for s in (0, 1, 2)}
                                    for a in ("random", "random_tall", "composite_high_strat_tall")}
    print("[S1.3 table runs] lr per seed:", out["s1_3_lr_of_table_runs"])
    # file dates of train_meta.json by learning rate (the 2e-4 runs are the first training batch)
    import os
    import time
    by = defaultdict(list)
    for d in sorted(RUNS.iterdir()):
        if re.match(r"^(Qwen3-8B|Llama-3.1-8B-Instruct)__.+_seed\d+$", d.name) and (d / "train_meta.json").exists():
            by[str(read_json(d / "train_meta.json").get("lr"))].append(os.path.getmtime(d / "train_meta.json"))
    day = lambda t: time.strftime("%Y-%m-%d", time.localtime(t))
    out["train_meta_file_dates_by_lr"] = {k: {"runs": len(v), "first": day(min(v)), "last": day(max(v))} for k, v in by.items()}
    out["arms_with_two_seeds_at_2e-4"] = len(out["arms_with_lr_2e-4"]["metaqa"]) - sum("merge" in k for k in out["arms_with_lr_2e-4"]["metaqa"])
    print("[dates]", out["train_meta_file_dates_by_lr"], "| arms with seeds 0-1 at 2e-4:", out["arms_with_two_seeds_at_2e-4"])
    dump("recipe_lr_audit", out)


if __name__ == "__main__":
    main()
