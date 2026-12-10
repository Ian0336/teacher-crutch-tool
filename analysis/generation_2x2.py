"""Same-task generation factorial (post-submission): train with/without retrieved evidence x test
closed-book/with evidence, plus the 50% plain-QA mix and the wrong-content twins.

Qwen3-8B, MetaQA, 3 training seeds, Hits@1 on the 1,800-question evaluation set.
  C    plain QA, closed-book test        runs/Qwen3-8B__random_e3_texpand_seed{s}
  D    plain QA, evidence at test        qa_evidence_evals/Qwen3-8B__random_e3_texpand_seed{s}__ev20_in320
  B    evidence-trained, closed-book     runs/Qwen3-8B__random_qaev_texpand_seed{s}
  A    evidence-trained, evidence        qa_evidence_evals/Qwen3-8B__random_qaev_texpand_seed{s}__ev20_in320
  Mcb / Mev   50% plain-QA mix           ...random_qamix...
  Bbad2 / Abad2  wrong-content twin v2 (hop- and entity-count-matched donor evidence)  ...random_qaevbad2...
  Bbad / Abad    wrong-content twin v1 (bank had a donor bug; kept for the record)      ...random_qaevbad...
The `__ev20_in320` directories are the corrected with-evidence evaluations (prompt budget 320
tokens); the `__ev20` directories are the truncated 160-token runs and are not used.

  python analysis/generation_2x2.py
"""
from __future__ import annotations

import numpy as np

from common import EVD, RUNS, contrast, detail, dump, fmt, hops, mean_of, per_q, read_json, rel

SEEDS = (0, 1, 2)
cb = lambda arm: [RUNS / f"Qwen3-8B__random_{arm}_texpand_seed{s}" for s in SEEDS]
ev = lambda arm: [EVD / f"Qwen3-8B__random_{arm}_texpand_seed{s}__ev20_in320" for s in SEEDS]
CELLS = {"C": cb("e3"), "D": ev("e3"), "B": cb("qaev"), "A": ev("qaev"), "Mcb": cb("qamix"), "Mev": ev("qamix"),
         "Bbad2": cb("qaevbad2"), "Abad2": ev("qaevbad2"), "Bbad": cb("qaevbad"), "Abad": ev("qaevbad")}
CONTRASTS = [("B-C", "B", "C"), ("A-D", "A", "D"), ("Bbad2-C", "Bbad2", "C"), ("Abad2-D", "Abad2", "D"),
             ("Bbad2-B", "Bbad2", "B"), ("Abad2-A", "Abad2", "A"), ("Mcb-C", "Mcb", "C"), ("Mcb-B", "Mcb", "B"),
             ("Mev-A", "Mev", "A"), ("Mev-D", "Mev", "D"), ("D-C", "D", "C"), ("A-B", "A", "B"),
             ("Bbad-C", "Bbad", "C"), ("Abad-D", "Abad", "D")]


def main() -> None:
    out = {"cells": {}, "contrasts": {}, "references": {}, "checks": {}}
    F, hop_of = {}, hops(CELLS["C"][0])
    for k, dirs in CELLS.items():
        F[k] = per_q(dirs)
        per_seed = [float(np.mean([float(r["hit1"]) for r in detail(d)])) for d in dirs]
        by_hop = {h: mean_of(F[k], [q for q in F[k] if hop_of[q] == h]) for h in ("1", "2", "3")}
        out["cells"][k] = {"hit1": mean_of(F[k]), "per_seed": per_seed, "by_hop": by_hop, "runs": [rel(d) for d in dirs]}
        print(f"{k:6s} Hits@1 {out['cells'][k]['hit1']:.4f} | per seed {' / '.join(f'{x:.4f}' for x in per_seed)} | "
              f"by hop {' / '.join(f'{by_hop[h]:.3f}' for h in ('1', '2', '3'))}")
    # with-evidence evaluations must be the corrected ones (budget 320, nothing truncated)
    metas = [read_json(d / "eval.json")["meta"] for k in ("D", "A", "Mev", "Abad2", "Abad") for d in CELLS[k]]
    out["checks"]["with_evidence_max_in"] = sorted({m["max_in"] for m in metas})
    out["checks"]["with_evidence_prompts_over_max_in"] = int(sum(m["prompts_over_max_in"] for m in metas))
    out["checks"]["with_evidence_prompt_tokens_max"] = int(max(m["prompt_tokens_max"] for m in metas))
    print("checks:", out["checks"])
    print()
    for name, x, y in CONTRASTS:
        c = contrast(F[x], F[y])
        c["by_hop"] = {h: contrast(F[x], F[y], qids=[q for q in F[x] if hop_of[q] == h])["mean"] for h in ("1", "2", "3")}
        c["per_seed"] = [a - b for a, b in zip(out["cells"][x]["per_seed"], out["cells"][y]["per_seed"])]
        out["contrasts"][name] = c
        seed_txt = " / ".join(f"{v:+.4f}" for v in c["per_seed"])
        hop_txt = " / ".join(f"{c['by_hop'][h]:+.3f}" for h in ("1", "2", "3"))
        print(f"{name:9s} {fmt(c)} | per seed {seed_txt} | per hop {hop_txt}")
    qs = sorted(F["A"])
    inter = contrast({q: F["A"][q] - F["D"][q] for q in qs}, {q: F["B"][q] - F["C"][q] for q in qs})
    out["contrasts"]["interaction"] = inter
    print(f"{'interact.':9s} {fmt(inter)}")
    for name in ("first", "all"):
        e = read_json(EVD / f"reference_{name}_cap20" / "eval.json")
        o = e["metrics"]["overall"]
        out["references"][f"copy_{name}"] = {"hit1": o["hit1"], "f1": o["f1"], "by_hop_hit1": {h: m["hit1"] for h, m in e["metrics"]["by_hop"].items()},
                                             "evidence_stats": e["meta"]["evidence_stats"]}
        print(f"reference copy-{name}: Hits@1 {o['hit1']:.4f} F1 {o['f1']:.4f} | evidence {e['meta']['evidence_stats']}")
    p = dump("generation_2x2", out)
    print(f"\n[wrote] {rel(p)}")


if __name__ == "__main__":
    main()
