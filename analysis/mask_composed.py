"""30% path masking for mask seeds 0/1/2, composed offline from the full candidate-score dumps.

Every verifier candidate is scored independently (one yes/no logit margin per prompt), so a
candidate whose path is hidden receives exactly the score it gets under the closed-book prompt.
For a given adapter a masking draw can therefore be composed from two dumps:
    evidence-trained adapter : unmasked candidate -> cell A score, masked -> cell B score
    evidence-naive adapter   : unmasked candidate -> cell D score, masked -> cell C score
The mask is `mask_draw(seed, qid, path, rate)` from src/metaqa_path_exec.py (sha256 keyed), i.e.
the same draw the direct `--eval-evidence masked` run uses. Mask seed 0 was also run directly;
this script validates (i) that every dump replays to its recorded F1 and (ii) the composition
against the direct mask-seed-0 run.

  PYTHONPATH=src python analysis/mask_composed.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

from common import MQ, ROOT, WQ, boot, dump, read_json, rel

sys.path.insert(0, str(ROOT / "src"))
from eval_metaqa import METRIC_KEYS, score_one  # noqa: E402
from metaqa_path_exec import mask_draw  # noqa: E402

MAX_PRED, THRESHOLD, RATE, MASK_SEEDS, SEEDS = 128, 0.0, 0.3, (0, 1, 2), (0, 1)


def load_dump(path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def score_question(row: dict, scores, *, fallback: str) -> dict:
    """fallback='top1': MetaQA rule (nothing accepted -> rank-0 path's candidates);
    fallback='none': WebQSP rule / MetaQA with fallback questions scored as empty."""
    cands = row["candidates"]
    kept = [c for c, s in zip(cands, scores) if s is not None and s >= THRESHOLD]
    fired = False
    if not kept and fallback == "top1":
        kept = [c for c in cands if c.get("path_rank") == 0]
        fired = bool(kept)
    out = score_one(" | ".join(c["candidate"] for c in kept[:MAX_PRED]), row["gold"])
    out["fallback_fired"] = fired
    return out


def replay(dmp, *, fallback: str) -> dict[str, float]:
    return {r["qid"]: score_question(r, [c["score"] for c in r["candidates"]], fallback=fallback)["f1"] for r in dmp}


def compose(ev_dump, noev_dump, *, mask_seed: int, fallback: str, dataset: str):
    noev = {r["qid"]: r for r in noev_dump}
    path_key = "path_signature" if dataset == "metaqa" else "path"
    per, n_c, n_m, all_m = {}, 0, 0, 0
    for row in ev_dump:
        other = noev[row["qid"]]
        assert len(other["candidates"]) == len(row["candidates"]), row["qid"]
        scores, masked_here = [], 0
        for c, c2 in zip(row["candidates"], other["candidates"]):
            assert c["candidate"] == c2["candidate"]
            m = mask_draw(mask_seed, str(row["qid"]), c[path_key], RATE)
            scores.append(c2["score"] if m else c["score"])
            masked_here += m
        n_c += len(scores); n_m += masked_here
        all_m += bool(scores) and masked_here == len(scores)
        per[row["qid"]] = score_question(row, scores, fallback=fallback)["f1"]
    return per, {"masked_candidate_fraction": n_m / n_c if n_c else 0.0, "questions_all_masked": int(all_m)}


def main() -> None:
    out = {}
    for dataset, base, pre, modes in (("metaqa", MQ, "twin_", ("top1", "none")), ("webqsp", WQ, "wq_twin_", ("none",))):
        dumps, max_dev = {}, 0.0
        for s in SEEDS:
            for cell in ("trainEV_testEV", "trainEV_testNOEV", "trainNOEV_testNOEV", "trainNOEV_testEV"):
                d = base / f"{pre}{cell}_seed{s}_dump"
                dumps[(cell, s)] = load_dump(d / "candidate_scores.jsonl")
                got = float(np.mean(list(replay(dumps[(cell, s)], fallback=modes[0]).values())))
                max_dev = max(max_dev, abs(got - read_json(d / "eval.json")["metrics"]["overall"]["f1"]))
        print(f"== {dataset}: dump replay vs recorded F1, max |dev| over 8 cells = {max_dev:.2e}")
        out[f"{dataset}_dump_replay_max_abs_dev"] = max_dev
        for adapter, hi_cell, lo_cell, hi, lo in (("EV", "trainEV_testEV", "trainEV_testNOEV", "A", "B"),
                                                  ("NOEV", "trainNOEV_testEV", "trainNOEV_testNOEV", "D", "C")):
            for mode in modes:
                label = {"top1": "with_fallback", "none": "scored_empty" if dataset == "metaqa" else "no_fallback"}[mode]
                rep_hi = [replay(dumps[(hi_cell, s)], fallback=mode) for s in SEEDS]
                rep_lo = [replay(dumps[(lo_cell, s)], fallback=mode) for s in SEEDS]
                qs = sorted(rep_hi[0])
                HI = np.array([np.mean([r[q] for r in rep_hi]) for q in qs])
                LO = np.array([np.mean([r[q] for r in rep_lo]) for q in qs])
                span = float((HI - LO).mean())
                rec = {"hi_cell": hi, "lo_cell": lo, "hi": float(HI.mean()), "lo": float(LO.mean()), "mask_seeds": {}}
                for k in MASK_SEEDS:
                    per, stats = [], []
                    for s in SEEDS:
                        pq, st = compose(dumps[(hi_cell, s)], dumps[(lo_cell, s)], mask_seed=k, fallback=mode, dataset=dataset)
                        per.append(pq); stats.append(st)
                    M = np.array([np.mean([p[q] for p in per]) for q in qs])
                    (l1, h1), = boot(M - HI)
                    rec["mask_seeds"][str(k)] = {"f1": float(M.mean()), "vs_hi": float((M - HI).mean()), "vs_hi_ci95": [l1, h1],
                                                "fraction_of_gap_lost": float(-(M - HI).mean() / span) if span else None,
                                                "masked_candidate_fraction": float(np.mean([s_["masked_candidate_fraction"] for s_ in stats])),
                                                "questions_all_masked": [s_["questions_all_masked"] for s_ in stats]}
                # direct mask-seed-0 run for comparison
                direct_dirs = [base / f"{pre}train{adapter}_testMASK30_m0_seed{s}" for s in SEEDS]
                tr = (lambda r: r["f1"]) if mode == "top1" or dataset == "webqsp" else (lambda r: 0.0 if r["fallback_fired"] else r["f1"])
                direct = float(np.mean([np.mean([tr(r) for r in read_json(d / "eval_detail.json")]) for d in direct_dirs]))
                rec["direct_mask_seed0_f1"] = direct
                out[f"{dataset}_{adapter}_{label}"] = rec
                ms = rec["mask_seeds"]
                print(f"   {dataset} {adapter:4s} {label:13s} {hi} {rec['hi']:.4f} {lo} {rec['lo']:.4f} | composed mask seeds 0/1/2: "
                      + " / ".join(f"{ms[str(k)]['f1']:.4f}" for k in MASK_SEEDS)
                      + " | gap lost " + " / ".join(f"{ms[str(k)]['fraction_of_gap_lost']:.2f}" for k in MASK_SEEDS)
                      + f" | direct seed-0 run {direct:.4f} | masked cand. "
                      + " / ".join(f"{ms[str(k)]['masked_candidate_fraction']:.3f}" for k in MASK_SEEDS)
                      + " | all-masked q " + " / ".join(str(ms[str(k)]['questions_all_masked']) for k in MASK_SEEDS))
    p = dump("mask_composed", out)
    print(f"\n[wrote] {rel(p)}")


if __name__ == "__main__":
    main()
