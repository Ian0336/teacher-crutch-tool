"""Candidate-set facts for appendix S3, from the saved verifier evaluations only.

MetaQA and WebQSP: candidates per question (mean, total, questions with none), and, per factorial
cell, the share of questions whose final prediction is empty (n_pred == 0) and therefore scores 0.
On WebQSP, which has no fallback, this is the share of questions where no candidate was accepted.
On MetaQA the prediction is taken after the top-path fallback, so this is NOT the fallback trigger
rate (that rate is computed from the re-scored runs in verifier_tables.py).

  python analysis/candidate_stats.py
"""
from __future__ import annotations

import json

import numpy as np

from common import MQ, WQ, detail, dump

CELLS = {"A": ("EV", "EV"), "B": ("EV", "NOEV"), "C": ("NOEV", "NOEV"), "D": ("NOEV", "EV")}


def main():
    out = {}
    for name, root, prefix in (("metaqa", MQ, "twin"), ("webqsp", WQ, "wq_twin")):
        d0 = detail(root / f"{prefix}_trainEV_testEV_seed0")
        keys = sorted(d0[0].keys())
        ncand_key = next(k for k in ("n_candidates", "n_cand", "num_candidates") if k in d0[0])
        nc = np.array([r[ncand_key] for r in d0])
        res = {"keys": keys, "questions": len(d0), "candidates_total": int(nc.sum()),
               "candidates_mean": float(nc.mean()), "questions_without_candidates": int((nc == 0).sum())}
        for cell, (tr, te) in CELLS.items():
            per_seed = []
            for s in (0, 1):
                recs = detail(root / f"{prefix}_train{tr}_test{te}_seed{s}")
                per_seed.append(float(np.mean([r["n_pred"] == 0 for r in recs])))
            res[f"empty_prediction_rate_{cell}"] = {"per_seed": per_seed, "mean": float(np.mean(per_seed))}
        out[name] = res
        print(name, json.dumps({k: v for k, v in res.items() if k != "keys"}))
        print("   keys:", keys)
    dump("candidate_stats", out)


if __name__ == "__main__":
    main()
