"""Section 4 / S1.1 target sweep: low-minus-high cardinality gap in Hits@1 by supervision target,
with the seeds 0-1 used when the analysis was first run and with every available seed.

MetaQA: nans_low_strat vs nans_high_strat (Qwen3-8B) under first / random-gold / all / expand.
WebQSP: nans_low vs nans_high under first / random-gold / expand; and nans_high vs random [first].
Matched-cardinality signals (three seeds) are recomputed as well.

  python analysis/selection_gaps.py
"""
from __future__ import annotations

from common import RS, RUNS, contrast, dump, per_q

Q = "Qwen3-8B"
WR = RS / "webqsp_runs"


def avail(root, arm):
    return sorted(int(p.name.rsplit("seed", 1)[1]) for p in root.glob(f"{Q}__{arm}_seed*") if (p / "eval_detail.json").exists())


def gap(root, lo, hi, seeds):
    c = contrast(per_q([root / f"{Q}__{lo}_seed{s}" for s in seeds]), per_q([root / f"{Q}__{hi}_seed{s}" for s in seeds]))
    return {"seeds": list(seeds), "low": c["a_mean"], "high": c["b_mean"], "gap": c["mean"], "ci95": c["ci95"], "excludes_zero": c["excludes_zero"]}


def sweep(root, pairs, label):
    res = {}
    for lo, hi, tgt in pairs:
        common = sorted(set(avail(root, lo)) & set(avail(root, hi)))
        res[tgt] = {}
        for name, seeds in (("two_seeds", [s for s in common if s < 2]), ("all_seeds", common)):
            if seeds:
                res[tgt][name] = gap(root, lo, hi, seeds)
                g = res[tgt][name]
                print(f"[{label}] {tgt:11s} seeds {seeds}: gap {g['gap']:+.4f} [{g['ci95'][0]:+.4f},{g['ci95'][1]:+.4f}]")
    for name in ("two_seeds", "all_seeds"):
        f = res.get("first", {}).get(name)
        for tgt in res:
            if tgt != "first" and f and name in res[tgt]:
                res[tgt][name]["relative_to_first"] = res[tgt][name]["gap"] / f["gap"] - 1
                print(f"[{label}] {tgt} vs first, {name}: {100 * res[tgt][name]['relative_to_first']:+.1f}%")
    return res


def main() -> None:
    out = {}
    out["metaqa"] = sweep(RUNS, [("nans_low_strat", "nans_high_strat", "first"), ("nans_low_strat_trandom", "nans_high_strat_trandom", "random-gold"),
                                 ("nans_low_strat_tall", "nans_high_strat_tall", "all"), ("nans_low_strat_texpand", "nans_high_strat_texpand", "expand")], "MetaQA")
    # the submitted text compares the two-seed random-gold gap with the first-target gap
    m = out["metaqa"]
    if "all_seeds" in m["first"] and "two_seeds" in m["random-gold"]:
        m["random-gold"]["two_seeds"]["relative_to_three_seed_first"] = m["random-gold"]["two_seeds"]["gap"] / m["first"]["all_seeds"]["gap"] - 1
    # lr-matched version: seeds 0-1 of the first-target arms were trained with lr 2e-4, seed 2 and all
    # random-gold / all / expand runs with 1e-4 (recipe_lr_audit.py)
    g2 = gap(RUNS, "nans_low_strat", "nans_high_strat", [2])
    m["first"]["seed_2_only_lr_1e-4"] = g2
    m["random-gold"]["two_seeds"]["relative_to_seed_2_first"] = m["random-gold"]["two_seeds"]["gap"] / g2["gap"] - 1
    print(f"[MetaQA] first, seed 2 only (lr 1e-4): gap {g2['gap']:+.4f} [{g2['ci95'][0]:+.4f},{g2['ci95'][1]:+.4f}]; random-gold relative to it "
          f"{100 * m['random-gold']['two_seeds']['relative_to_seed_2_first']:+.1f}%")
    out["webqsp"] = sweep(WR, [("nans_low", "nans_high", "first"), ("nans_low_trandom", "nans_high_trandom", "random-gold"),
                               ("nans_low_texpand", "nans_high_texpand", "expand")], "WebQSP")
    out["webqsp_nans_high_vs_random_first"] = {}
    for name, seeds in (("two_seeds", (0, 1)), ("all_seeds", tuple(avail(WR, "nans_high")))):
        c = contrast(per_q([WR / f"{Q}__nans_high_seed{s}" for s in seeds]), per_q([WR / f"{Q}__random_seed{s}" for s in seeds]))
        out["webqsp_nans_high_vs_random_first"][name] = {"seeds": list(seeds), "delta": c["mean"], "ci95": c["ci95"]}
        print(f"[WebQSP] nans_high vs random [first], seeds {list(seeds)}: {c['mean']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]")
    out["matched_cardinality"] = {}
    for arm in ("mcomposite_low", "msubg_low", "mlqs_high"):
        seeds = sorted(set(avail(RUNS, arm)) & set(avail(RUNS, "mrandom")))
        c = contrast(per_q([RUNS / f"{Q}__{arm}_seed{s}" for s in seeds]), per_q([RUNS / f"{Q}__mrandom_seed{s}" for s in seeds]))
        out["matched_cardinality"][arm] = {"seeds": seeds, "delta": c["mean"], "ci95": c["ci95"], "excludes_zero": c["excludes_zero"]}
        print(f"[matched] {arm} vs mrandom, seeds {seeds}: {c['mean']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]")
    dump("selection_gaps", out)


if __name__ == "__main__":
    main()
