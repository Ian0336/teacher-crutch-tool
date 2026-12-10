"""Properties of the same-task generation training banks (appendix S12), from the saved bank files only.

For the faithful bank (random_qaev), the 50% mix (random_qamix) and the two wrong-content twins
(random_qaevbad = v1, built with the donor bug; random_qaevbad2 = v2, hop- and count-matched):
rows, rows carrying evidence, how often the shown block contains a gold answer, and, for the twins,
how many rows show exactly the block of the donor recorded for them (v1 fails this for the rows
affected by the bug), whether donors share hop and entity count with the row, and whether any row
shows its own block.

  python analysis/bank_stats.py
"""
from __future__ import annotations

import json

from common import ROOT, dump

SEL = ROOT / "results" / "selection_runs"


def load(name):
    return [json.loads(l) for l in open(SEL / f"{name}.jsonl", encoding="utf-8") if l.strip()]


def block(r):
    return (r.get("evidence_path"), tuple(r.get("evidence_cands") or ()))


def gold_any(r):
    gold = {str(a).strip().lower() for a in r["answers"]}
    return any(str(c).strip().lower() in gold for c in (r.get("evidence_cands") or ()))


def main():
    own = {r["qid"]: r for r in load("random_qaev")}
    out = {}
    faithful = list(own.values())
    out["faithful"] = {"rows": len(faithful),
                       "rows_with_evidence": sum("user_content" in r for r in faithful),
                       "gold_in_block": sum(gold_any(r) for r in faithful) / len(faithful),
                       "mean_entities": sum(len(r.get("evidence_cands") or ()) for r in faithful) / len(faithful)}
    mix = load("random_qamix")
    out["mix"] = {"rows": len(mix), "rows_with_evidence": sum("user_content" in r for r in mix)}
    for tag in ("random_qaevbad", "random_qaevbad2"):
        rows = load(tag)
        keys = sorted(rows[0].keys())
        n = len(rows)
        shown_is_recorded_donor = same_hop = same_count = self_donor = shown_is_own = 0
        for r in rows:
            d = own.get(r.get("donor_qid"))
            o = own[r["qid"]]
            if d is not None:
                shown_is_recorded_donor += block(r) == block(d)
                same_hop += int(d["hop"]) == int(r["hop"])
            same_count += len(r.get("evidence_cands") or ()) == len(o.get("evidence_cands") or ())
            self_donor += r.get("donor_qid") == r["qid"]
            shown_is_own += block(r) == block(o)
        out[tag] = {"rows": n, "keys": keys,
                    "shown_block_is_recorded_donors_own_block": shown_is_recorded_donor,
                    "recorded_donor_same_hop": same_hop,
                    "shown_entity_count_equals_own_count": same_count,
                    "donor_is_self": self_donor, "shown_block_equals_own_block": shown_is_own,
                    "gold_in_shown_block": sum(gold_any(r) for r in rows) / n,
                    "distinct_recorded_donors": len({r.get("donor_qid") for r in rows}),
                    "distinct_shown_blocks": len({block(r) for r in rows}),
                    "mean_entities_shown": sum(len(r.get("evidence_cands") or ()) for r in rows) / n}
    for k, v in out.items():
        print(k, json.dumps({a: b for a, b in v.items() if a != "keys"}))
    dump("bank_stats", out)


if __name__ == "__main__":
    main()
