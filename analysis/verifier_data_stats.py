"""Verifier training-set sizes for appendix S3.2, from the saved training files and their metadata.

For the MetaQA path verifier and the WebQSP verifier, with and without evidence in the prompt:
number of rows, yes / no labels, source questions, and the sampling caps recorded at build time;
also checks that the two prompt versions contain the same (qid, candidate, label) rows.

  python analysis/verifier_data_stats.py
"""
from __future__ import annotations

import json
from collections import Counter

from common import ROOT, dump

FILES = {
    "metaqa": (ROOT / "results/selection_runs/random_pathverifier.jsonl", ROOT / "results/selection_runs/random_pathverifier_noev.jsonl"),
    "webqsp": (ROOT / "data/webqsp/selection_runs/random_execverifier.jsonl", ROOT / "data/webqsp/selection_runs/random_execverifier_noev.jsonl"),
}


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    out = {}
    for name, (ev, noev) in FILES.items():
        a, b = load(ev), load(noev)
        lab = Counter(r["label"] for r in a)
        same = [(r["qid"], r["candidate"], r["label"]) for r in a] == [(r["qid"], r["candidate"], r["label"]) for r in b]
        meta = json.loads(ev.with_suffix(".meta.json").read_text())
        out[name] = {"rows": len(a), "rows_noev": len(b), "yes": lab["yes"], "no": lab["no"],
                     "source_questions": len({str(r["qid"]).split("#")[0] for r in a}),
                     "same_rows_in_both_prompt_versions": same,
                     "pos_per_q": meta.get("pos_per_q"), "neg_per_q": meta.get("neg_per_q"),
                     "top_k_paths": meta.get("top_k_paths"), "candidate_cap_per_path": meta.get("candidate_cap_per_path"),
                     "max_hops": meta.get("max_hops"), "undirected": meta.get("undirected")}
        print(name, json.dumps(out[name]))
    dump("verifier_data_stats", out)


if __name__ == "__main__":
    main()
