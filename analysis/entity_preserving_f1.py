"""Sensitivity of the verifier set-F1 to the scorer's delimiter split (appendix S3).

The verifier evaluation joins the accepted candidate names with " | " and scores the string with
eval_metaqa.score_one, which re-splits it on |, comma, semicolon, newline and the word "and".
Candidate names that contain one of these (e.g. "Frankenstein and the Monster from Hell") are
therefore broken up and counted as wrong, in every cell alike. This script re-scores the saved
predictions keeping each accepted candidate intact (split on " | " only) and compares.

  python analysis/entity_preserving_f1.py
"""
from __future__ import annotations

import re

import numpy as np

from common import MQ, WQ, N_BOOT, BOOT_SEED, detail, dump

norm = lambda s: re.sub(r"\s+", " ", s.strip().lower())


def gold_map(dump_dir) -> dict:
    """qid -> full gold answer list, from a saved candidate-score dump (eval_detail.json keeps
    only the first eight gold answers as a preview)."""
    import json
    out = {}
    with open(dump_dir / "candidate_scores.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.setdefault(r["qid"], r["gold"])
    return out


def f1_intact(rec, gold) -> float:
    preds = {norm(p) for p in rec["pred"].split(" | ") if p.strip()}
    gold = {norm(g) for g in gold}
    tp = len(preds & gold)
    if not tp:
        return 0.0
    p, r = tp / len(preds), tp / len(gold)
    return 2 * p * r / (p + r)


def cell(root, pattern, seeds, gold):
    saved, intact = {}, {}
    for s in seeds:
        for r in detail(root / pattern.format(s=s)):
            saved.setdefault(r["qid"], []).append(float(r["f1"]))
            g = gold.get(r["qid"])
            if g is None:                      # no candidate at all: empty prediction, score 0
                assert not r["pred"].strip(), r["qid"]
                g = r["gold"]
            intact.setdefault(r["qid"], []).append(f1_intact(r, g))
    return ({q: float(np.mean(v)) for q, v in saved.items()}, {q: float(np.mean(v)) for q, v in intact.items()})


def boot(d):
    rng = np.random.default_rng(BOOT_SEED)
    b = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    out = {}
    golds = {"mq": gold_map(MQ / "twin_trainEV_testEV_seed0_dump"), "wq": gold_map(WQ / "wq_twin_trainEV_testEV_seed0_dump")}
    for name, root, prefix, gk in (("Qwen3-8B MetaQA", MQ, "twin", "mq"), ("Qwen3-8B WebQSP", WQ, "wq_twin", "wq"),
                                   ("Llama-3.1-8B MetaQA", MQ, "llama_twin", "mq")):
        cells = {k: cell(root, f"{prefix}_train{tr}_test{te}" + "_seed{s}", (0, 1), golds[gk])
                 for k, (tr, te) in {"A": ("EV", "EV"), "B": ("EV", "NOEV"), "C": ("NOEV", "NOEV"), "D": ("NOEV", "EV")}.items()}
        q = sorted(cells["A"][0])
        res = {}
        for which, idx in (("saved", 0), ("intact", 1)):
            m = {k: float(np.mean([cells[k][idx][x] for x in q])) for k in "ABCD"}
            bc = np.array([cells["B"][idx][x] - cells["C"][idx][x] for x in q])
            ad = np.array([cells["A"][idx][x] - cells["D"][idx][x] for x in q])
            res[which] = {"cells": m, "B-C": [float(bc.mean())] + boot(bc), "A-D": [float(ad.mean())] + boot(ad),
                          "interaction": [float((ad - bc).mean())] + boot(ad - bc)}
        changed = sum(1 for x in q if abs(cells["A"][0][x] - cells["A"][1][x]) > 1e-12)
        res["questions_whose_A_score_changes"] = changed
        out[name] = res
        print(name, f"(questions whose cell-A score changes: {changed} of {len(q)})")
        for which in ("saved", "intact"):
            r = res[which]
            print(f"  {which:6s} A {r['cells']['A']:.4f} B {r['cells']['B']:.4f} C {r['cells']['C']:.4f} D {r['cells']['D']:.4f} | "
                  f"B-C {r['B-C'][0]:+.4f} [{r['B-C'][1]:+.4f},{r['B-C'][2]:+.4f}]  A-D {r['A-D'][0]:+.4f} [{r['A-D'][1]:+.4f},{r['A-D'][2]:+.4f}]  "
                  f"int {r['interaction'][0]:+.4f} [{r['interaction'][1]:+.4f},{r['interaction'][2]:+.4f}]")
    dump("entity_preserving_f1", out)


if __name__ == "__main__":
    main()
