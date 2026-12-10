"""WebQSP lessons (appendix S6), from saved evaluations, the lesson bank and the WebQSP dataset files.

1. Net gain of `random_lessons [expand]` over `random [expand]`, three seeds each.
2. Train-only name-map ablation (`random_lessons_trainonly`, two seeds): against the three
   baseline seeds (the pairing behind the printed +0.0173) and against the matching two seeds.
3. A stratum decomposition of the net gain with a definition that can be re-run:
     edge-taught    a lesson about the question's topic entity stores one of its gold answers
     answer-taught  not edge-taught, but a gold answer is stored as an answer of some lesson
     uncovered      neither
   (The stratum assignment behind the values printed in an earlier version of the appendix was not saved.)

  python analysis/webqsp_lessons.py
"""
from __future__ import annotations

import json
import re

import numpy as np

from common import ROOT, RS, contrast, dump, per_q

WR = RS / "webqsp_runs"
norm = lambda s: re.sub(r"\s+", " ", str(s).strip().lower())
run = lambda tag, seeds: [WR / f"Qwen3-8B__{tag}_seed{s}" for s in seeds]
seg = lambda rel: rel.split(".")[-1].replace("_", " ").strip()   # relation phrase, as in src/webqsp_lessons.py


def main() -> None:
    out = {}
    base3 = per_q(run("random_texpand", (0, 1, 2)), "hit1")
    base2 = per_q(run("random_texpand", (0, 1)), "hit1")
    les3 = per_q(run("random_lessons_texpand", (0, 1, 2)), "hit1")
    to2 = per_q(run("random_lessons_trainonly_texpand", (0, 1)), "hit1")
    out["lessons_minus_baseline_3v3"] = contrast(les3, base3)
    out["trainonly_minus_baseline_2v3"] = contrast(to2, base3)
    out["trainonly_minus_baseline_2v2"] = contrast(to2, base2)
    for k in ("lessons_minus_baseline_3v3", "trainonly_minus_baseline_2v3", "trainonly_minus_baseline_2v2"):
        c = out[k]
        print(f"[{k}] {c['mean']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}] n={c['n']}")

    # ---- strata ------------------------------------------------------------------------------
    ents = [l.strip() for l in open(ROOT / "data/webqsp/entities.txt", encoding="utf-8")]
    mid2name = {}
    for l in open(ROOT / "data/webqsp/mid2name.tsv", encoding="utf-8"):
        p = l.rstrip("\n").split("\t")
        if len(p) >= 2:
            mid2name[p[0]] = p[1]
    raw = {}
    with open(ROOT / "data/webqsp/test_simple.json", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                raw[r["id"]] = r
    by_head, pool, n_les = {}, set(), 0
    for l in open(ROOT / "data/webqsp/selection_runs/random_lessons.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if "#les" not in r["qid"]:
            continue
        n_les += 1
        # A lesson question is "what is the <relation phrase> of <head name>" (lesson_question in
        # src/webqsp_lessons.py). The head name is what follows that prefix, which is rebuilt from
        # the row's own `rel` field. A pattern that splits on " of " cannot recover it: head names
        # ("United States of America") and relation phrases ("place of birth") both contain " of ".
        pre = f"what is the {seg(r['rel'])} of "
        if not r["question"].startswith(pre):
            raise SystemExit(f"lesson row {r['qid']}: the question does not start with its relation prefix")
        a = {norm(x) for x in r["answers"]}
        by_head.setdefault(norm(r["question"][len(pre):]), []).append(a)
        pool |= a
    qa = {}
    for l in open(ROOT / "data/webqsp/qa/qa_test.jsonl", encoding="utf-8"):
        r = json.loads(l)
        qa[r["qid"]] = r
    strata = {"edge_taught": [], "answer_taught": [], "uncovered": []}
    for qid in les3:
        gold = {norm(x) for x in qa[qid]["answers"]}
        heads = [norm(mid2name[ents[e]]) for e in raw[qid]["entities"] if ents[e] in mid2name] if qid in raw else []
        edge = any(gold & s for h in heads for s in by_head.get(h, []))
        strata["edge_taught" if edge else ("answer_taught" if gold & pool else "uncovered")].append(qid)
    out["lesson_rows"] = n_les
    out["strata"] = {}
    for k, qs in strata.items():
        c = contrast(les3, base3, qids=qs)
        out["strata"][k] = {"n": len(qs), "share": len(qs) / len(les3), "baseline_hit1": c["b_mean"], "delta": c["mean"], "ci95": c["ci95"]}
        print(f"[stratum {k:13s}] n={len(qs):4d} baseline {c['b_mean']:.3f} delta {c['mean']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]")
    tot = sum(v["n"] * v["delta"] for v in out["strata"].values()) / len(les3)
    out["strata_weighted_sum"] = tot
    print(f"[check] size-weighted sum of the stratum deltas {tot:+.4f} = net {out['lessons_minus_baseline_3v3']['mean']:+.4f}")
    dump("webqsp_lessons", out)


if __name__ == "__main__":
    main()
