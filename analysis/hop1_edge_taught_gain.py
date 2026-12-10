"""Hop-1 gain of the lesson arms on the evaluation questions whose needed fact was taught, under
the canonical-template coverage rule, which gives the coverage of the two path-mined banks
(8.0% / 27.2%); the 99.8% of the full-KG bank is computed by exposure_audit.py.

Rule (src/metaqa_fullkg_lessons.py `coverage_report`): a hop-1 evaluation question is covered when
the bank holds a lesson for (relation, direction, topic entity), where the relation is the outgoing
relation of the topic entity whose neighbours overlap the gold answers most (`classify_1hop` ==
"same_dir") and lesson keys are recovered by the canonical template matcher (`taught_keys_of_bank`).

For each bank: n covered, baseline and arm Hits@1 (mean over training seeds), paired difference with
a question-level bootstrap, on covered and on not-covered hop-1 questions.

  PYTHONPATH=src python analysis/hop1_edge_taught_gain.py
"""
from __future__ import annotations

import json
import sys

from common import ROOT, RUNS, contrast, dump, per_q

sys.path.insert(0, str(ROOT / "src"))
from eval_metaqa import sample_eval_set  # noqa: E402
from load_metaqa import load_graph  # noqa: E402
from metaqa_fullkg_lessons import taught_keys_of_bank  # noqa: E402
from taught_edges import classify_1hop, make_kg_helpers  # noqa: E402

Q = "Qwen3-8B"
# The full-KG bank is not scored here: `taught_keys_of_bank` recognizes canonical phrasings only, so
# it misses the 92 reworded lessons, 27 of which are exactly the lessons of hop-1 evaluation
# questions (fullkg_build_recount.py). Its coverage and exposure are computed by exposure_audit.py.
BANKS = {"lessons": "random_lessons", "lessonsfull": "random_lessonsfull"}


def main() -> None:
    g = load_graph()
    is_movie, edges_from = make_kg_helpers(g)
    h1 = [r for r in sample_eval_set(600, seed=0) if int(r.get("hop", 0)) == 1]
    seeds = (0, 1, 2)
    base = per_q([RUNS / f"{Q}__random_e3_texpand_seed{s}" for s in seeds])
    out = {"rule": "classify_1hop == same_dir with taught_keys_of_bank (src/metaqa_fullkg_lessons.py coverage_report)", "n_hop1": len(h1)}
    for name, bank in BANKS.items():
        rows = [json.loads(l) for l in open(ROOT / f"results/selection_runs/{bank}.jsonl")]
        taught = taught_keys_of_bank(rows)
        lab = {r["qid"]: classify_1hop(r, edges_from, is_movie, taught, set()) for r in h1}
        cov = [q for q, v in lab.items() if v == "same_dir"]
        unc = [q for q, v in lab.items() if v != "same_dir"]
        arm = per_q([RUNS / f"{Q}__{bank}_texpand_seed{s}" for s in seeds])
        res = {"taught_keys": len(taught), "covered": len(cov), "coverage": len(cov) / len(h1),
               "labels": {k: sum(v == k for v in lab.values()) for k in sorted(set(lab.values()))}}
        for nm, qs in (("covered", cov), ("not_covered", unc), ("all_hop1", list(lab))):
            if not qs:
                continue
            c = contrast(arm, base, qs)
            res[nm] = {"n": len(qs), "base": c["b_mean"], "arm": c["a_mean"], "delta": c["mean"], "ci95": c["ci95"]}
            print(f"{name:12s} {nm:12s} n={len(qs):3d}  {c['b_mean']:.4f} -> {c['a_mean']:.4f}  {c['mean']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]")
        print(f"{name:12s} coverage {len(cov)}/{len(h1)} = {100 * len(cov) / len(h1):.1f}%  labels {res['labels']}")
        out[name] = res
    # coverage only (no 8B runs exist for it): the KG-random control bank of the Qwen3-4B pilot.
    # Canonical-phrasing matcher, so reworded lessons are not counted (lower bound).
    rows = [json.loads(l) for l in open(ROOT / "results/selection_runs/random_fullkg26k.jsonl")]
    taught = taught_keys_of_bank(rows)
    lab = [classify_1hop(r, edges_from, is_movie, taught, set()) for r in h1]
    out["fullkg26k_coverage_only"] = {"lesson_rows": sum("#les" in str(r.get("qid", "")) for r in rows), "taught_keys": len(taught),
                                      "covered": sum(v == "same_dir" for v in lab), "coverage": sum(v == "same_dir" for v in lab) / len(h1)}
    # add the reworded lessons: an uncovered question counts if a lesson with the needed relation names
    # its topic entity and stores only valid tails of the needed (entity, relation, direction) group
    from collections import defaultdict
    by_rel = defaultdict(list)
    from metaqa_fullkg_lessons import recover_entity
    for r in rows:
        if "#les" in str(r.get("qid", "")) and not all(recover_entity(r.get("rel", ""), r["question"])):
            by_rel[r.get("rel", "")].append(r)                 # the reworded lessons only
    out["fullkg26k_coverage_only"]["reworded_lessons"] = sum(len(v) for v in by_rel.values())
    extra = 0
    for r, v in zip(h1, lab):
        if v == "same_dir":
            continue
        head = (r.get("topic_entity") or "").strip()
        nb = defaultdict(set)
        for rel_, t, _ in edges_from(head):
            nb[rel_].add(t)
        gold = {str(a) for a in r["answers"]}
        best = max(nb, key=lambda k: len(gold & nb[k])) if nb else None
        if best and any(head.lower() in x["question"].lower() and set(map(str, x["answers"])) <= nb[best] for x in by_rel.get(best, [])):
            extra += 1
    c = out["fullkg26k_coverage_only"]
    c["covered_by_a_reworded_lesson"] = extra
    c["covered_including_reworded"] = c["covered"] + extra
    c["coverage_including_reworded"] = (c["covered"] + extra) / len(h1)
    print("fullkg26k coverage:", out["fullkg26k_coverage_only"])
    dump("hop1_edge_taught_gain", out)


if __name__ == "__main__":
    main()
