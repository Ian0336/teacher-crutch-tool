"""Coverage / exact-exposure audit of the full-KG lesson arm (offline, no model calls).

Hop-1 (600 evaluation questions), three nested notions for the question's gold (entity, relation,
direction) fact:
  group    : a lesson group for that (entity, relation, direction) exists in the bank
  bank     : the lesson's stored answer list equals the question's gold answer set
  expanded : the first k=4 stored answers (the rows actually used as SFT targets under
             `--target expand --expand-k 4`) equal the gold answer set
Hop-2 (600 questions), for a chain head -r1-> B -r2-> gold that uses the ordered relation pair
(r1, r2) REQUIRED BY THE QUESTION TEMPLATE:
  group    : both (head, r1) and (B, r2) lesson groups exist
  bank     : additionally B is in the first lesson's answer list and gold in the second's
  exposed  : additionally both are within the first k=4 answers, i.e. were SFT targets
A hop-2 question is in a stratum if AT LEAST ONE gold answer has such a chain (`all_exposed`: every
gold answer has one). Transitions of fullkg vs the epoch-matched random [expand] baseline are
counted over question-seed pairs; the stratum delta is the seed-averaged paired difference with a
question-level bootstrap (10,000 resamples).

Two defects of the first version of this script were fixed on 2026-12-02 after a recount:
(i) lesson groups were keyed by the lower-cased entity name, which merges 13 of the 112,445
groups (e.g. "ReGeneration" / "Regeneration") -- keys are now case-sensitive; (ii) any two lesson
edges reaching a gold answer were accepted -- the chain must now use the relation pair the template
asks for. The required pair is derived from the data: for every 2-hop template, the ordered pair
whose execution from the topic entity (topic entity removed) reproduces the gold answer set for
the largest number of that template's evaluation questions. The old "any two lesson edges" rule is
still computed, with case-sensitive keys, as a reference (`hop2_reference_any_two_edges`).

Reads results/selection_runs/random_fullkg.jsonl and saved eval_detail.json only.

  PYTHONPATH=src python analysis/exposure_audit.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict

import numpy as np

from common import ROOT, RUNS, boot, dump, rel

sys.path.insert(0, str(ROOT / "src"))
from eval_metaqa import norm, sample_eval_set  # noqa: E402
from load_metaqa import load_graph  # noqa: E402
from metaqa_composition import PARA_ATTR, PARA_MOVIE  # noqa: E402
from metaqa_path_exec import question_template  # noqa: E402
from taught_edges import make_kg_helpers  # noqa: E402

EXPAND_K = 4
BANK = ROOT / "results/selection_runs/random_fullkg.jsonl"
REL_PATTERNS = {  # relation named by the benchmark's question template (hop-1)
    "directed_by": r"direct",
    "written_by": r"writ|wrote|written|author|screenplay|script",
    "starred_actors": r"\bact|star|appear",
    "release_year": r"releas",
    "in_language": r"language",
    "has_genre": r"genre|kind of|sort of|type of",
    "has_tags": r"describ|words|terms|topics|about",
}


def parse_bank(path):
    """(rel, direction, entity) -> stored answer list, via all paraphrase templates (case-sensitive entity)."""
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    targets, unparsed, n_les = {}, 0, 0
    for r in rows:
        if "#les" not in str(r.get("qid", "")):
            continue
        n_les += 1
        q = r["question"].lower()
        matches = set()
        for direction, templates in (("attr", PARA_ATTR), ("movie", PARA_MOVIE)):
            for t in templates.get(r["rel"], []):
                pre, _, suf = t.lower().partition("{n}")
                if q.startswith(pre) and q.endswith(suf) and len(q) >= len(pre) + len(suf):
                    ent = r["question"][len(pre): len(r["question"]) - len(suf)] if suf else r["question"][len(pre):]
                    matches.add((r["rel"], direction, ent.strip()))
        if len(matches) != 1:
            unparsed += 1
            continue
        targets[next(iter(matches))] = r["answers"]
    return rows, targets, unparsed, n_les


def load_hit(run_dir) -> dict[str, float]:
    return {d["qid"]: float(d["hit1"]) for d in json.loads((run_dir / "eval_detail.json").read_text())}


def strata_any_two_edges(rec, edges_from, targets) -> dict:
    """Reference rule of the first version: any two lesson edges that reach a gold answer."""
    head = (rec.get("topic_entity") or "").strip()
    gold = {str(a) for a in rec["answers"]}
    flags = {"group": set(), "bank": set(), "exposed": set()}
    if not head:
        return {k: False for k in flags} | {"all_exposed": False}
    for rel1, B, d1 in edges_from(head):
        t1 = targets.get((rel1, d1, head))
        for rel2, a2, d2 in edges_from(B):
            if a2 not in gold:
                continue
            t2 = targets.get((rel2, d2, B))
            if t1 is None or t2 is None:
                continue
            flags["group"].add(a2)
            if norm(B) in {norm(x) for x in t1} and norm(a2) in {norm(x) for x in t2}:
                flags["bank"].add(a2)
            if norm(B) in {norm(x) for x in t1[:EXPAND_K]} and norm(a2) in {norm(x) for x in t2[:EXPAND_K]}:
                flags["exposed"].add(a2)
    return {k: bool(v) for k, v in flags.items()} | {"all_exposed": bool(gold) and flags["exposed"] >= gold}


def reach(edges_from, head):
    """(rel1, rel2) -> {endpoint: set of bridges}, forward chaining from the topic entity."""
    out = defaultdict(lambda: defaultdict(set))
    for rel1, B, _ in edges_from(head):
        for rel2, a2, _ in edges_from(B):
            out[(rel1, rel2)][a2].add(B)
    return out


def required_pairs(two, edges_from):
    """template -> the ordered relation pair that reproduces the gold answer set (topic entity
    removed) for most of that template's questions; plus a per-template report."""
    per_q, votes, by_t = {}, defaultdict(Counter), defaultdict(list)
    for r in two:
        head = (r.get("topic_entity") or "").strip()
        gold = {str(a) for a in r["answers"]}
        rc = reach(edges_from, head)
        per_q[r["qid"]] = (head, gold, rc)
        t = question_template(r)
        by_t[t].append(r["qid"])
        for pair, ans in rc.items():
            if set(ans) - {head} == gold:
                votes[t][pair] += 1
    pair_of, report = {}, {}
    for t, qids in by_t.items():
        pair = votes[t].most_common(1)[0][0] if votes[t] else None
        pair_of[t] = pair
        report[t] = {"n": len(qids), "pair": list(pair) if pair else None,
                     "gold_set_reproduced": int(sum(pair is not None and set(per_q[q][2].get(pair, {})) - {per_q[q][0]} == per_q[q][1] for q in qids)),
                     "all_gold_reached": int(sum(pair is not None and per_q[q][1] <= set(per_q[q][2].get(pair, {})) for q in qids))}
    return pair_of, report, per_q


def strata_required(rec, pair, per_q, is_movie, targets) -> dict:
    head, gold, rc = per_q[rec["qid"]]
    flags = {"group": set(), "bank": set(), "exposed": set()}
    if pair is not None and head:
        rel1, rel2 = pair
        t1 = targets.get((rel1, "attr" if is_movie(head) else "movie", head))
        for a2, bridges in rc.get(pair, {}).items():
            if a2 not in gold:
                continue
            for B in bridges:
                t2 = targets.get((rel2, "attr" if is_movie(B) else "movie", B))
                if t1 is None or t2 is None:
                    continue
                flags["group"].add(a2)
                if norm(B) in {norm(x) for x in t1} and norm(a2) in {norm(x) for x in t2}:
                    flags["bank"].add(a2)
                if norm(B) in {norm(x) for x in t1[:EXPAND_K]} and norm(a2) in {norm(x) for x in t2[:EXPAND_K]}:
                    flags["exposed"].add(a2)
    return {k: bool(v) for k, v in flags.items()} | {"all_exposed": bool(gold) and flags["exposed"] >= gold}


def pooled_transitions(bases, arms, qids) -> dict:
    P = Counter()
    for base, arm in zip(bases, arms):
        wrong = [q for q in qids if base[q] < 0.5]
        right = [q for q in qids if base[q] >= 0.5]
        P["pairs"] += len(qids)
        P["baseline_wrong"] += len(wrong); P["corrected"] += sum(arm[q] >= 0.5 for q in wrong)
        P["baseline_right"] += len(right); P["regressed"] += sum(arm[q] < 0.5 for q in right)
    d = dict(P)
    d["correction_rate"] = P["corrected"] / P["baseline_wrong"] if P["baseline_wrong"] else None
    d["regression_rate"] = P["regressed"] / P["baseline_right"] if P["baseline_right"] else None
    d["net_delta"] = (P["corrected"] - P["regressed"]) / P["pairs"] if P["pairs"] else None
    return d


def seedavg_delta(bases, arms, qids) -> dict:
    a = np.array([np.mean([r[q] for r in arms]) for q in qids])
    b = np.array([np.mean([r[q] for r in bases]) for q in qids])
    (lo, hi), = boot(a - b)
    return {"n": len(qids), "base": float(b.mean()), "arm": float(a.mean()), "delta": float((a - b).mean()), "ci95": [lo, hi]}


def main() -> None:
    g = load_graph()
    is_movie, edges_from = make_kg_helpers(g)
    rows, targets, unparsed, n_les = parse_bank(BANK)
    taught = set(targets)
    n_lower = len({(r_, d_, e_.lower()) for r_, d_, e_ in targets})
    print(f"[bank] {rel(BANK)}: lesson rows {n_les}, parsed keys {len(targets)} (case-sensitive; "
          f"{len(targets) - n_lower} would merge if lower-cased), unparsed {unparsed}")
    ev = sample_eval_set(600, seed=0)
    one = [r for r in ev if int(r["hop"]) == 1]
    two = [r for r in ev if int(r["hop"]) == 2]
    out = {"bank": {"lesson_rows": n_les, "parsed_keys": len(targets), "unparsed": unparsed,
                    "keys_merged_if_lowercased": len(targets) - n_lower,
                    "expanded_rows_including_base": int(sum(min(EXPAND_K, len(r["answers"])) for r in rows))}}

    # ---- hop-1 coverage -------------------------------------------------------------------
    c, flag = Counter(), {}
    for r in one:
        head = r["topic_entity"]
        answers = {norm(a) for a in r["answers"]}
        possible = [rl for rl, pat in REL_PATTERNS.items() if re.search(pat, question_template(r))]
        c["questions"] += 1
        if len(possible) != 1:
            c["unmatched_or_ambiguous"] += 1
            continue
        key = (possible[0], "attr" if is_movie(head) else "movie", head)
        bank_set = {norm(x) for x in targets.get(key, [])}
        exp_set = {norm(x) for x in targets.get(key, [])[:EXPAND_K]}
        c["group_present"] += key in taught
        c["bank_answer_set_exact"] += bank_set == answers
        c["expanded_answer_set_exact"] += exp_set == answers
        c["expanded_any_gold_present"] += bool(answers & exp_set)
        flag[r["qid"]] = {"bank_exact": bank_set == answers, "expanded_exact": exp_set == answers}
    bank_questions = {norm(l["question"]) for l in rows}
    c["verbatim_eval_questions_in_bank"] = sum(norm(r["question"]) in bank_questions for r in ev)
    out["hop1_coverage"] = dict(c)
    print("[hop-1] coverage counts:", dict(c))

    # ---- hop-2 strata (required relation pair, case-sensitive keys) ---------------------------
    pair_of, tmpl_report, per_q = required_pairs(two, edges_from)
    n_pairs = len({tuple(v["pair"]) for v in tmpl_report.values() if v["pair"]})
    n_exact = sum(v["gold_set_reproduced"] for v in tmpl_report.values())
    n_cover = sum(v["all_gold_reached"] for v in tmpl_report.values())
    print(f"[hop-2] {len(tmpl_report)} templates, {n_pairs} distinct required relation pairs; the required pair reproduces "
          f"the gold set for {n_exact}/{len(two)} questions and reaches every gold answer for {n_cover}/{len(two)}")
    st = {r["qid"]: strata_required(r, pair_of[question_template(r)], per_q, is_movie, targets) for r in two}
    ref = {r["qid"]: strata_any_two_edges(r, edges_from, targets) for r in two}
    agg = {k: int(sum(st[q][k] for q in st)) for k in ("group", "bank", "exposed", "all_exposed")}
    agg_ref = {k: int(sum(ref[q][k] for q in ref)) for k in ("group", "bank", "exposed", "all_exposed")}
    out["hop2_required_relations"] = {"templates": len(tmpl_report), "distinct_relation_pairs": n_pairs,
                                      "gold_set_reproduced": int(n_exact), "all_gold_reached": int(n_cover)}
    out["hop2_strata_counts"] = agg | {"n": len(two)}
    out["hop2_reference_any_two_edges"] = agg_ref | {"n": len(two)}
    out["hop2_all_exposed_only_via_other_relations"] = sorted(q for q in st if ref[q]["all_exposed"] and not st[q]["all_exposed"])
    print("[hop-2] strata, required relations (any gold answer):", agg, "of", len(two))
    print("[hop-2] reference, any two lesson edges             :", agg_ref)

    strata = {"exposed_any": [q for q in st if st[q]["exposed"]],
              "group_not_exposed": [q for q in st if st[q]["group"] and not st[q]["exposed"]],
              "all_exposed": [q for q in st if st[q]["all_exposed"]],
              "all_2hop": list(st)}
    out["hop2_transitions"] = {}
    for model, base_stub, seeds in (("Qwen3-8B", "random_e3_texpand", (0, 1, 2)), ("Llama-3.1-8B-Instruct", "random_texpand", (0, 1))):
        bases = [load_hit(RUNS / f"{model}__{base_stub}_seed{s}") for s in seeds]
        arms = [load_hit(RUNS / f"{model}__random_fullkg_texpand_seed{s}") for s in seeds]
        res = {}
        for name, qids in strata.items():
            if not qids:
                continue
            res[name] = {"pooled": pooled_transitions(bases, arms, qids), "delta_hit1_seedavg": seedavg_delta(bases, arms, qids)}
            p, d = res[name]["pooled"], res[name]["delta_hit1_seedavg"]
            print(f"  {model:22s} {name:18s} n={d['n']:3d} corrected {p['corrected']:3d}/{p['baseline_wrong']:4d} ({p['correction_rate']:.3f}) "
                  f"regressed {p['regressed']:3d}/{p['baseline_right']:3d} ({(p['regression_rate'] or 0):.3f}) net {p['net_delta']:+.4f} | "
                  f"delta {d['delta']:+.4f} [{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]")
        out["hop2_transitions"][model] = res

    # ---- hop-1 gain by exact target exposure (Qwen, 3 seeds) -------------------------------
    bases = [load_hit(RUNS / f"Qwen3-8B__random_e3_texpand_seed{s}") for s in (0, 1, 2)]
    arms = [load_hit(RUNS / f"Qwen3-8B__random_fullkg_texpand_seed{s}") for s in (0, 1, 2)]
    qids1 = [r["qid"] for r in one]
    groups = {"exposed_exact": [q for q in qids1 if q in flag and flag[q]["expanded_exact"]],
              "not_exposed_exact": [q for q in qids1 if q in flag and not flag[q]["expanded_exact"]],
              "unmatched": [q for q in qids1 if q not in flag],
              "all_hop1": qids1}
    out["hop1_gain_by_exposure"] = {}
    for name, qids in groups.items():
        if not qids:
            continue
        out["hop1_gain_by_exposure"][name] = d = seedavg_delta(bases, arms, qids)
        print(f"  hop-1 {name:18s} n={d['n']:3d} base {d['base']:.3f} -> fullkg {d['arm']:.3f}  delta {d['delta']:+.4f} [{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]")
    p = dump("exposure_audit", out)
    print(f"\n[wrote] {rel(p)}")


if __name__ == "__main__":
    main()
