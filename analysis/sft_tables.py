"""Closed-book SFT arms (Tables 2, 4, 5 of the paper): absolute Hits@1 and paired deltas.

Absolute values are seed means read from each run's eval_detail.json (never obtained by
subtraction). Deltas pair questions by qid against the matched baseline after averaging
per-question scores over seeds; 95% percentile bootstrap, 10,000 resamples.

  python analysis/sft_tables.py
"""
from __future__ import annotations

import numpy as np

from common import RUNS, contrast, dump, fmt, hops, mean_of, per_q, rel

Q, L = "Qwen3-8B", "Llama-3.1-8B-Instruct"


def dirs(model: str, stub: str, n: int):
    return [RUNS / f"{model}__{stub}_seed{s}" for s in range(n)]


# arm label -> (model, run-dir stub, n seeds)
ARMS = {
    # Qwen3-8B, 3 seeds
    "q_random_expand_e3": (Q, "random_e3_texpand", 3),     # random [expand], epoch-matched (3 epochs)
    "q_random_all": (Q, "random_tall", 3),                 # random [all]
    "q_split": (Q, "random_split", 3),
    "q_splitbad": (Q, "random_splitbad", 3),
    "q_clarify": (Q, "random_clarify_tclarify", 3),
    "q_clarifybad": (Q, "random_clarifybad_tclarify", 3),
    "q_kgexpl": (Q, "random_kgexpl_tkgexpl", 3),
    "q_lessons": (Q, "random_lessons_texpand", 3),
    "q_lessonsfull": (Q, "random_lessonsfull_texpand", 3),
    "q_fullkg": (Q, "random_fullkg_texpand", 3),
    "q_aux": (Q, "random_aux_texpand", 3),
    "q_pool_original": (Q, "pool_original_texpand", 3),
    "q_nans_low_strat_e3": (Q, "nans_low_strat_e3_texpand", 3),
    # Llama-3.1-8B-Instruct, 2 seeds
    "l_random_expand": (L, "random_texpand", 2),
    "l_random_all": (L, "random_tall", 2),
    "l_split": (L, "random_split", 2),
    "l_splitbad": (L, "random_splitbad", 2),
    "l_clarify": (L, "random_clarify_tclarify", 2),
    "l_clarifybad": (L, "random_clarifybad_tclarify", 2),
    "l_lessonsfull": (L, "random_lessonsfull_texpand", 2),
    "l_fullkg": (L, "random_fullkg_texpand", 2),
}

# (table, arm, matched baseline)
CONTRASTS = [
    ("T2", "q_split", "q_random_expand_e3"),
    ("T2", "q_splitbad", "q_random_expand_e3"),
    ("T2", "q_clarify", "q_random_all"),
    ("T2", "q_clarifybad", "q_random_all"),
    ("T2", "q_kgexpl", "q_random_expand_e3"),
    ("T4", "q_lessons", "q_random_expand_e3"),
    ("T4", "q_lessonsfull", "q_random_expand_e3"),
    ("T4", "q_fullkg", "q_random_expand_e3"),
    ("T4", "q_aux", "q_random_expand_e3"),
    ("T4", "q_pool_original", "q_random_expand_e3"),
    ("T4text", "q_fullkg", "q_lessonsfull"),
    ("T4text", "q_fullkg", "q_nans_low_strat_e3"),
    ("T5", "l_split", "l_random_expand"),
    ("T5", "l_splitbad", "l_random_expand"),
    ("T5", "l_clarify", "l_random_all"),
    ("T5", "l_clarifybad", "l_random_all"),
    ("T5", "l_lessonsfull", "l_random_expand"),
    ("T5", "l_fullkg", "l_random_expand"),
]


def main() -> None:
    cells, hop_of, out = {}, None, {"arms": {}, "contrasts": {}}
    for name, (model, stub, n) in ARMS.items():
        ds = dirs(model, stub, n)
        missing = [rel(d) for d in ds if not (d / "eval_detail.json").exists()]
        if missing:
            print(f"[missing] {name}: {missing}")
            continue
        cells[name] = per_q(ds)
        if hop_of is None:
            hop_of = hops(ds[0])
        per_seed = [float(np.mean([float(r["hit1"]) for r in __import__("common").detail(d)])) for d in ds]
        by_hop = {h: mean_of(cells[name], [q for q in cells[name] if hop_of[q] == h]) for h in ("1", "2", "3")}
        out["arms"][name] = {"hit1": mean_of(cells[name]), "per_seed": per_seed, "by_hop": by_hop,
                             "n_seeds": n, "n_questions": len(cells[name]), "runs": [rel(d) for d in ds]}
        print(f"{name:22s} Hits@1 {out['arms'][name]['hit1']:.4f}  per seed {[round(x, 4) for x in per_seed]}  "
              f"by hop {' / '.join(f'{by_hop[h]:.3f}' for h in ('1', '2', '3'))}")
    print()
    for table, arm, base in CONTRASTS:
        if arm not in cells or base not in cells:
            continue
        c = contrast(cells[arm], cells[base])
        c["by_hop"] = {}
        for h in ("1", "2", "3"):
            qs = [q for q in cells[arm] if hop_of[q] == h]
            c["by_hop"][h] = contrast(cells[arm], cells[base], qids=qs)
        out["contrasts"][f"{arm}__minus__{base}"] = {"table": table, **c}
        print(f"{table:6s} {arm:16s} - {base:20s} {fmt(c)}  abs {c['a_mean']:.4f} vs {c['b_mean']:.4f} | "
              + " ".join(f"hop{h} {fmt(c['by_hop'][h])}" for h in ("1", "2", "3")))
    p = dump("sft_tables", out)
    print(f"\n[wrote] {rel(p)}")


if __name__ == "__main__":
    main()
