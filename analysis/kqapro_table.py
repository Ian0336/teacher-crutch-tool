"""KQA Pro single-answer check: per-policy Hits@1 and Entity-F1 with deltas vs the matched random subset.

Reads the saved eval.json of every Qwen3-8B KQA Pro run (target `expand`; 1,200 validation
questions, 400 per difficulty level). Only aggregate metrics were saved for these runs (no
per-question file), so deltas are differences of seed means without a paired interval.
Families (compare only within a family: the training budgets differ, see n_train):
  eo     entity-answer-only training subsets evaluated on entity-answer questions (2 seeds);
         matched baseline `random_eo`
  mixed  mixed answer types (1 seed); matched baseline `random`
  strat  difficulty-stratified variants (1 seed, an earlier round with a larger budget);
         matched baseline `diff_stratified` (the difficulty-stratified random subset)

  python analysis/kqapro_table.py
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from common import RS, dump, read_json, rel

KQ = RS / "kqapro_runs"


def main() -> None:
    runs = defaultdict(list)
    for d in sorted(KQ.glob("Qwen3-8B__*_texpand_seed*")):
        m = re.match(r"Qwen3-8B__(.+)_texpand_seed(\d+)$", d.name)
        if not m or not (d / "eval.json").exists():
            continue
        o = read_json(d / "eval.json")["metrics"]["overall"]
        runs[m.group(1)].append({"seed": int(m.group(2)), "hit1": o["hit1"], "f1": o["f1"], "n": o["n"],
                                 "n_train": read_json(d / "train_meta.json")["n_examples"]})
    table = {}
    for pol, rs in runs.items():
        fam = "eo" if pol.endswith("_eo") else ("strat" if pol.endswith("_strat") or pol == "diff_stratified" else "mixed")
        table[pol] = {"family": fam, "n_seeds": len(rs), "hit1": float(np.mean([r["hit1"] for r in rs])),
                      "f1": float(np.mean([r["f1"] for r in rs])), "n_eval": rs[0]["n"],
                      "n_train": sorted({r["n_train"] for r in rs}),
                      "hit1_per_seed": [r["hit1"] for r in sorted(rs, key=lambda r: r["seed"])]}
    base = {"eo": "random_eo", "mixed": "random", "strat": "diff_stratified"}
    for pol, t in table.items():
        b = table[base[t["family"]]]
        t["baseline"] = base[t["family"]]
        t["d_hit1"] = t["hit1"] - b["hit1"]
        t["d_f1"] = t["f1"] - b["f1"]
    zs = {k: read_json(KQ / f"{f}.json")["metrics"]["overall"] for k, f in
          (("zeroshot_mixed", "eval_zeroshot_Qwen3-8B"), ("zeroshot_eo", "eval_zeroshot_eo_Qwen3-8B"))}
    for fam in ("eo", "mixed", "strat"):
        budgets = sorted({b for t in table.values() if t["family"] == fam for b in t["n_train"]})
        print(f"== family {fam} (baseline {base[fam]}; training examples {budgets})")
        for pol, t in sorted(((p, t) for p, t in table.items() if t["family"] == fam), key=lambda x: -x[1]["hit1"]):
            print(f"   {pol:26s} seeds {t['n_seeds']} Hits@1 {t['hit1']:.4f} ({t['d_hit1']:+.4f}) | F1 {t['f1']:.4f} ({t['d_f1']:+.4f})")
    print("zero-shot:", {k: (round(v["hit1"], 4), round(v["f1"], 4)) for k, v in zs.items()})
    summary = {}
    for fam in ("eo", "mixed", "strat"):
        rows = {p: t for p, t in table.items() if t["family"] == fam and p != base[fam]}
        best = max(rows, key=lambda p: rows[p]["d_hit1"])
        worst = min(rows, key=lambda p: rows[p]["d_hit1"])
        summary[fam] = {"baseline": base[fam], "baseline_hit1": table[base[fam]]["hit1"], "n_policies": len(rows),
                        "n_train": sorted({b for t in table.values() if t["family"] == fam for b in t["n_train"]}),
                        "n_above_baseline": sum(t["d_hit1"] > 0 for t in rows.values()),
                        "best": [best, rows[best]["d_hit1"]], "worst": [worst, rows[worst]["d_hit1"]]}
        print(f"{fam}: {summary[fam]['n_above_baseline']} of {len(rows)} policies above {base[fam]} on Hits@1; "
              f"best {best} {rows[best]['d_hit1']:+.4f}; worst {worst} {rows[worst]['d_hit1']:+.4f}")
    r = table["random_eo"]["hit1_per_seed"]
    summary["random_eo_seed_range"] = abs(r[0] - r[1])
    print(f"random_eo per seed {r} (range {abs(r[0] - r[1]):.4f})")
    out = {"policies": table, "zeroshot": {k: {"hit1": v["hit1"], "f1": v["f1"], "n": v["n"]} for k, v in zs.items()},
           "summary": summary}
    p = dump("kqapro_table", out)
    print(f"[wrote] {rel(p)}")


if __name__ == "__main__":
    main()
