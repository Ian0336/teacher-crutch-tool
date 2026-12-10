"""Interaction (A-D)-(B-C) for the Llama-3.1-8B-Instruct MetaQA verifier factorial (Table 3, row 3),
and, as a self-check, the same quantity for the Qwen MetaQA row (published +0.245 [+0.230,+0.260]).
Same procedure as the other scripts: seed-averaged per-question set-F1, paired by qid, question bootstrap."""
import numpy as np
from common import MQ, per_q, N_BOOT, BOOT_SEED

def cells(prefix):
    get = lambda tr, te: per_q([MQ / f"{prefix}twin_train{tr}_test{te}_seed{s}" for s in (0, 1)], "f1")
    return get("EV", "EV"), get("EV", "NOEV"), get("NOEV", "NOEV"), get("NOEV", "EV")

for name, prefix in (("Qwen MetaQA (check)", ""), ("Llama MetaQA", "llama_")):
    A, B, C, D = cells(prefix)
    q = sorted(set(A) & set(B) & set(C) & set(D))
    d = np.array([(A[k] - D[k]) - (B[k] - C[k]) for k in q])
    rng = np.random.default_rng(BOOT_SEED)
    boots = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"{name}: n={len(q)} A={np.mean([A[k] for k in q]):.4f} B={np.mean([B[k] for k in q]):.4f} "
          f"C={np.mean([C[k] for k in q]):.4f} D={np.mean([D[k] for k in q]):.4f} "
          f"interaction {d.mean():+.4f} [{lo:+.4f},{hi:+.4f}]")
