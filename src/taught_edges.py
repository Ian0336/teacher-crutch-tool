"""Edge-taught strata of the evaluation questions, and a recall^k readout for an exploratory
set of arms that the paper does not report.

Helper functions from this module (edge-taught strata, bootstrap) are reused by the
coverage report of metaqa_fullkg_lessons.py and by fullkg_hop2_audit.py.

  per-hop implantation recall = same-direction-taught 1-hop Hits@1
  recall^k hypothesis        = does 2-hop track (per-hop recall)^2 ?

Test-question facts (rel, direction, head) are recovered from KG ground truth
(head = topic_entity; direction = attr if head is a Movie else movie; rel =
relation whose KG neighbour set best covers the gold answers). Taught facts come
from the #les rows of random_lessons_rev.jsonl, keyed identically via
recover_entity. 2-hop chains are rebuilt H->B->ans from the KG and labelled by
how many of the two edges were taught (in the direction chaining needs).

All Δ are paired bootstrap (pair by qid, seed-averaged Hits@1, 10k resamples,
95% CI). Aggregate Δ here match src/stats.py exactly (cross-check).

  python src/taught_edges.py [--runs-dir results/runs]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import config
from eval_metaqa import sample_eval_set
from load_metaqa import load_graph
from metaqa_composition import PARA_ATTR, recover_entity

MODEL = "Qwen3-4B"
ARMS = {  # label -> run-dir stub (seed appended)
    "random (base)":         "random_seed",
    "random_texpand LoRA":   "random_texpand_seed",
    "random_texpand fullFT": "random_texpand_lr1e-05_ltfull_seed",
    "lessons LoRA":          "random_lessons_texpand_seed",
    "lessons fullFT":        "random_lessons_texpand_lr1e-05_ltfull_seed",
    "lessons_rev LoRA":      "random_lessons_rev_texpand_seed",
    "lessons_rev fullFT":    "random_lessons_rev_texpand_lr1e-05_ltfull_seed",
}


def build_taught(sel_dir: Path):
    les = [r for r in (json.loads(l) for l in open(sel_dir / "random_lessons_rev.jsonl") if l.strip())
           if "#les" in str(r.get("qid", ""))]

    def lf(r):
        d, n = recover_entity(r["rel"], r["question"])
        return (r["rel"], d, n.strip().lower()) if (d and n) else None
    fwd = {f for f in (lf(r) for r in les if "rev" not in str(r["qid"])) if f}
    rev = {f for f in (lf(r) for r in les if "rev" in str(r["qid"])) if f}
    return fwd, rev


def make_kg_helpers(g):
    def is_movie(e):
        return e in g and g.nodes[e].get("kind") == "Movie"

    def edges_from(head):
        """Edges whose HEAD is `head` when chaining forward: (rel, neighbour, direction)."""
        d, want_rev = (("attr", False) if is_movie(head) else ("movie", True))
        if head not in g:
            return []
        return [(e.get("kind"), str(v), d) for _, v, e in g.out_edges(head, data=True)
                if bool(e.get("rev", False)) == want_rev]
    return is_movie, edges_from


def classify_1hop(rec, edges_from, is_movie, fwd, rev):
    head = (rec.get("topic_entity") or "").strip()
    nb = defaultdict(set)
    for rel, v, _ in edges_from(head):      # [] if head missing / not in graph
        nb[rel].add(v)
    if not nb:
        return "unmatched"
    gold = {str(a) for a in rec["answers"]}
    best, best_ov = None, -1
    for rel, ns in nb.items():
        ov = len(gold & ns)
        if ov > best_ov:
            best, best_ov = rel, ov
    if best is None or best_ov == 0:
        return "unmatched"
    d = "attr" if is_movie(head) else "movie"
    f = (best, d, head.lower())
    return "same_dir" if f in fwd else "reverse_only" if f in rev else "untaught"


def label_2hop(rec, edges_from, taught):
    head = (rec.get("topic_entity") or "").strip()
    gold = {str(a) for a in rec["answers"]}
    if not head:
        return "none"
    best = "none"
    for rel1, B, d1 in edges_from(head):
        f1 = (rel1, d1, head.lower())
        for rel2, a2, d2 in edges_from(B):
            if a2 in gold:
                t = int(f1 in taught) + int((rel2, d2, B.lower()) in taught)
                if t == 2:
                    return "both"
                if t == 1 and best == "none":
                    best = "one"
    return best


def load_arm(runs_dir: Path, stub: str):
    seeds = []
    for sd in (0, 1):
        f = runs_dir / f"{MODEL}__{stub}{sd}" / "eval_detail.json"
        if f.exists():
            seeds.append({d["qid"]: d for d in json.loads(f.read_text())})
    if not seeds:
        return None
    qids = set.intersection(*[set(s) for s in seeds])
    return {q: float(np.mean([s[q]["hit1"] for s in seeds])) for q in qids}


def boot(pol, base, qids, rng, n_boot=10000):
    qids = [q for q in qids if q in pol and q in base]
    if not qids:
        return float("nan"), float("nan"), float("nan"), 0
    d = np.array([pol[q] - base[q] for q in qids])
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="results/runs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    runs_dir = Path(args.runs_dir)
    rng = np.random.default_rng(args.seed)

    g = load_graph()
    is_movie, edges_from = make_kg_helpers(g)
    fwd, rev = build_taught(config.SELECTION_DIR)
    taught = fwd | rev
    print(f"taught facts: forward={len(fwd)} reverse={len(rev)}")

    ev = sample_eval_set(600, seed=0)
    one = [r for r in ev if r["hop"] == 1]
    two = [r for r in ev if r["hop"] == 2]
    s1 = {r["qid"]: classify_1hop(r, edges_from, is_movie, fwd, rev) for r in one}
    s2 = {r["qid"]: label_2hop(r, edges_from, taught) for r in two}
    print("1-hop strata:", dict(Counter(s1.values())))
    print("2-hop strata:", dict(Counter(s2.values())))

    hit = {name: load_arm(runs_dir, stub) for name, stub in ARMS.items()}
    hit = {k: v for k, v in hit.items() if v is not None}

    def acc(h, qids):
        v = [h[q] for q in qids if q in h]
        return float(np.mean(v)) if v else float("nan")

    q = {
        "same": [k for k, x in s1.items() if x == "same_dir"],
        "rev": [k for k, x in s1.items() if x == "reverse_only"],
        "unt": [k for k, x in s1.items() if x == "untaught"],
        "1h": [r["qid"] for r in one],
        "2h": [r["qid"] for r in two],
        "2h_both": [k for k, x in s2.items() if x == "both"],
    }

    print("\n=== Table 1: per-hop implantation recall (1-hop Hits@1 by stratum) ===")
    print(f"{'arm':24s} | same-dir(n={len(q['same'])}) | rev-only(n={len(q['rev'])}) "
          f"| untaught | 1h ALL | 2hop | 3hop")
    for name, h in hit.items():
        h3 = acc(h, [r["qid"] for r in ev if r["hop"] == 3])
        print(f"{name:24s} | {acc(h, q['same']):11.3f} | {acc(h, q['rev']):11.3f} "
              f"| {acc(h, q['unt']):8.3f} | {acc(h, q['1h']):6.3f} | {acc(h, q['2h']):4.3f} | {h3:.3f}")

    print("\n=== Table 2: recall^2 hypothesis (p = same-dir recall; 2h_both = both-edges-taught) ===")
    print(f"{'arm':24s} |   p   |  p^2  | 2h_both(n={len(q['2h_both'])}) | 2h ALL")
    for name, h in hit.items():
        p = acc(h, q['same'])
        print(f"{name:24s} | {p:.3f} | {p*p:.3f} | {acc(h, q['2h_both']):13.3f} | {acc(h, q['2h']):.3f}")

    print("\n=== Key paired-bootstrap contrasts (Δ Hits@1 [95% CI]) ===")
    contrasts = [
        ("REVERSAL, rev-only stratum: rev vs les",      "lessons_rev LoRA",   "lessons LoRA",          q['rev']),
        ("REVERSAL, rev-only stratum: revFT vs lesFT",  "lessons_rev fullFT", "lessons fullFT",        q['rev']),
        ("CAPACITY, same-dir stratum: lesFT vs les",    "lessons fullFT",     "lessons LoRA",          q['same']),
        ("per-hop recall (same-dir): revFT vs base",    "lessons_rev fullFT", "random (base)",         q['same']),
        ("aggregate 1-hop: revFT vs expand-base",       "lessons_rev fullFT", "random_texpand fullFT", q['1h']),
        ("2-hop BOTH-taught: revFT vs base",            "lessons_rev fullFT", "random (base)",         q['2h_both']),
        ("2-hop BOTH-taught: revFT vs expand-base",     "lessons_rev fullFT", "random_texpand fullFT", q['2h_both']),
        ("aggregate 2-hop: revFT vs expand-base",       "lessons_rev fullFT", "random_texpand fullFT", q['2h']),
    ]
    for tag, pol, base, qids in contrasts:
        if pol in hit and base in hit:
            m, lo, hi, n = boot(hit[pol], hit[base], qids, rng)
            sig = "✓" if (lo > 0 or hi < 0) else " "
            print(f"  {tag:44s} Δ={m:+.3f} [{lo:+.3f},{hi:+.3f}] n={n} {sig}")


if __name__ == "__main__":
    main()
