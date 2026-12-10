"""Full-KG lessons — decoupled lessons at maximum coverage.

The working hypothesis is decoupled-lesson gain ~ coverage x headroom - dilution, and the
measured per-covered-question effect is large (edge-taught hop-1 +0.134) while the
AGGREGATE gain is small (+0.0196) only because pool-path mining covers ~1/3 of the
hop-1 eval stratum. This builder removes the coverage bottleneck: instead of mining
lessons from training-question gold paths (transductive, partial), it enumerates the
ENTIRE KG — one lesson per (head entity, relation, direction) group, answers = the
full valid tail set — so every fact the eval set can need is taught, in BOTH
directions.

Design invariants (kept identical to augment.py run_lessons for comparability):
  * canonical question templates  = PARA_*[rel][0] == augment.py AUXQ_* phrasings
  * answers: leak-filtered (no answer string inside the question), sorted, cap 8
  * rows: {"qid": "kg#les<i>[rev][p<k>]", "hop": 1, "rel", "question", "answers"}
    ("#les" in qid => sft_train._is_lesson, --lesson-weight applies; "rev" marks
    reverse-orientation rows)
  * dedup: exact normalized-string against base subset + eval set (sample_eval_set
    600/hop seed=0) + already-emitted lessons. On a collision the fact is NOT
    dropped: we fall back to the next paraphrase variant of the SAME fact, so
    coverage survives while no test question string is ever trained on.

Inductive, not transductive: mining uses no question information at all (the KG
only), so the paper's transductive-coverage caveat does not apply to this arm.

Arms:
  python src/metaqa_fullkg_lessons.py build --policy random --tag fullkg
      -> random_fullkg.jsonl        (~all KG groups; the max-coverage arm)
  python src/metaqa_fullkg_lessons.py build --policy random --tag fullkg26k \
      --cap 25905
      -> random_fullkg26k.jsonl     (the first 25,905 KG groups = the lesson count of lessonsfull; 25,814 of them yield a lesson:
                                     the relevance control — KG-random facts vs
                                     pool-path-relevant facts at equal budget)
  python src/metaqa_fullkg_lessons.py coverage --subset random_lessonsfull
      -> eval-coverage report for any existing lesson bank (contrast table)

Every build prints: group/row accounting, eval-collision + paraphrase-fallback
counts, lesson share, per-relation histogram, and the EVAL coverage report
(hop-1 same-direction taught %, hop-2 both-edges-taught %) used for the
predictions written before the run (see PREDICTIONS.md).
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from collections import Counter, defaultdict

import config
from metaqa_composition import (PARA_ATTR, PARA_MOVIE, load_jsonl, norm_q,
                                phi_of, recover_entity, write_rows)


# ---------------------------------------------------------------------------
# KG group enumeration
# ---------------------------------------------------------------------------
def iter_kg_groups(g) -> list[tuple[str, str, bool, list[str]]]:
    """All (head, rel, rev, sorted tails) groups in the KG, deterministically
    ordered by crc32 so any --cap prefix is an unbiased sample of the KG (not an
    alphabetical slice)."""
    per_head: dict[tuple[str, str, bool], set] = defaultdict(set)
    for u, v, a in g.edges(data=True):
        per_head[(str(u), str(a.get("kind")), bool(a.get("rev", False)))].add(str(v))
    groups = [(h, r, rv, sorted(ts)) for (h, r, rv), ts in per_head.items()]
    groups.sort(key=lambda x: zlib.crc32(f"{x[0]}\t{x[1]}\t{int(x[2])}".encode()))
    return groups


def group_lesson(head: str, rel: str, rev: bool, tails: list[str], ans_cap: int,
                 seen: set, eval_q: set, max_variants: int):
    """One lesson row for a (head, rel, direction) group; on a string collision
    fall back to the next paraphrase variant of the same fact. Returns
    (row | None, variant_index | None, blocked_by_eval: bool)."""
    templates = (PARA_MOVIE if rev else PARA_ATTR).get(rel)
    if not templates:
        return None, None, False
    hit_eval = False
    for k in range(min(max_variants, len(templates))):
        q = templates[k].format(n=head)
        ql = norm_q(q)
        if ql in seen:
            hit_eval = hit_eval or (ql in eval_q)
            continue
        answers = [t for t in tails if t.lower() not in ql][:ans_cap]
        if not answers:
            return None, None, hit_eval
        return {"hop": 1, "rel": rel, "question": q, "answers": answers}, k, hit_eval
    return None, None, hit_eval


# ---------------------------------------------------------------------------
# EVAL coverage report (taught set known at build time)
# ---------------------------------------------------------------------------
def coverage_report(g, taught: set, header: str) -> None:
    """taught = {(rel, 'attr'|'movie', head_lower)}; report the fraction of eval
    questions whose needed fact(s) are taught in the direction chaining needs."""
    from eval_metaqa import sample_eval_set
    from taught_edges import classify_1hop, label_2hop, make_kg_helpers

    is_movie, edges_from = make_kg_helpers(g)
    recs = sample_eval_set(600, seed=0)
    c1 = Counter(classify_1hop(r, edges_from, is_movie, taught, set())
                 for r in recs if int(r.get("hop", 0)) == 1)
    c2 = Counter(label_2hop(r, edges_from, taught)
                 for r in recs if int(r.get("hop", 0)) == 2)
    n1, n2 = sum(c1.values()), sum(c2.values())
    print(f"\n=== EVAL coverage — {header} ===")
    print(f"hop-1 (n={n1}): same-dir taught {c1['same_dir']} ({c1['same_dir']/max(1,n1):.1%}) | "
          f"untaught {c1['untaught']} | unmatched {c1['unmatched']}")
    print(f"hop-2 (n={n2}): both edges taught {c2['both']} ({c2['both']/max(1,n2):.1%}) | "
          f"one {c2['one']} | none {c2['none']}")


def taught_keys_of_bank(rows) -> set:
    """(rel, direction, head_lower) keys of a bank's #les rows, via the canonical
    template matcher (variant-0 phrasings only; p>0 paraphrase rows re-teach the
    same key, so canonical rows suffice)."""
    keys = set()
    for r in rows:
        if "#les" not in str(r.get("qid", "")):
            continue
        d, n = recover_entity(r.get("rel", ""), r["question"])
        if d and n:
            keys.add((r["rel"], d, n.strip().lower()))
    return keys


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------
def run_build(args) -> None:
    from eval_metaqa import sample_eval_set
    from load_metaqa import load_graph

    print("[fullkg] loading graph + base subset + eval set...", file=sys.stderr)
    g = load_graph()
    base_rows = load_jsonl(config.SELECTION_DIR / f"{args.policy}.jsonl")

    eval_q = {norm_q(r["question"]) for r in sample_eval_set(600, seed=0)}
    seen = {norm_q(r["question"]) for r in base_rows} | eval_q

    groups = iter_kg_groups(g)
    if args.cap:
        groups = groups[:args.cap]

    lessons, taught = [], set()
    n_fwd = n_rev = n_eval_hits = n_fallback = n_dropped = 0
    rel_hist = Counter()
    for head, rel, rev, tails in groups:
        row, k, hit_eval = group_lesson(head, rel, rev, tails, args.ans_cap,
                                        seen, eval_q, args.variants_on_collision)
        n_eval_hits += int(hit_eval)
        if row is None:
            n_dropped += 1
            continue
        seen.add(norm_q(row["question"]))
        n_fallback += int(k > 0)
        i = len(lessons)
        row["qid"] = f"kg#les{i}" + ("rev" if rev else "") + (f"p{k}" if k else "")
        lessons.append(row)
        taught.add((rel, "movie" if rev else "attr", head.lower()))
        rel_hist[rel] += 1
        n_rev += int(rev)
        n_fwd += int(not rev)

    out_rows = base_rows + lessons
    out = config.SELECTION_DIR / f"{args.policy}_{args.tag}.jsonl"
    write_rows(out, out_rows)

    comp, atom, phi = phi_of(out_rows)
    n_ans = [len(r["answers"]) for r in lessons]
    share = len(lessons) / max(1, len(out_rows))
    print(f"[fullkg] wrote {out}", file=sys.stderr)
    print(f"[fullkg] KG groups: {len(groups)} candidates{' (capped)' if args.cap else ''}"
          f" -> {len(lessons)} lessons ({n_fwd} fwd + {n_rev} rev) | dropped {n_dropped}")
    print(f"[fullkg] eval-string collisions {n_eval_hits} -> paraphrase-fallback kept {n_fallback}"
          f" (a colliding fact is re-phrased, never trained verbatim)")
    print(f"[fullkg] rows: {len(base_rows)} base + {len(lessons)} lessons = {len(out_rows)}"
          f" | lesson share {share:.3f} | phi={phi:.2f} (coverage arm; phi not the lever)")
    print(f"[fullkg] answers/lesson mean {sum(n_ans)/max(1,len(n_ans)):.2f} | "
          f"relations {dict(rel_hist.most_common())}")
    print("=== sample lessons ===")
    for r in lessons[:3] + [l for l in lessons if l["qid"].endswith("rev")][:2]:
        print(f"- [{r['qid']}] {r['question']} -> {r['answers'][:3]}"
              f"{'...' if len(r['answers']) > 3 else ''}")
    coverage_report(g, taught, f"{args.policy}_{args.tag} (taught at build time)")


# ---------------------------------------------------------------------------
# coverage (standalone, any existing bank)
# ---------------------------------------------------------------------------
def run_coverage(args) -> None:
    from load_metaqa import load_graph

    rows = load_jsonl(config.SELECTION_DIR / f"{args.subset}.jsonl")
    keys = taught_keys_of_bank(rows)
    n_les = sum(1 for r in rows if "#les" in str(r.get("qid", "")))
    print(f"[coverage] {args.subset}: {n_les} lesson rows -> {len(keys)} recovered "
          f"(rel, direction, head) taught keys")
    coverage_report(load_graph(), keys, args.subset)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)

    b = sub.add_parser("build", help="base subset + full-KG lesson bank (max coverage dial)")
    b.add_argument("--policy", default="random")
    b.add_argument("--tag", required=True, help="output suffix, e.g. fullkg / fullkg26k")
    b.add_argument("--cap", type=int, default=0,
                   help="keep only the first N groups of the crc32-shuffled KG "
                        "(0 = whole KG; 25905 = the lesson count of random_lessonsfull)")
    b.add_argument("--ans-cap", type=int, default=8)
    b.add_argument("--variants-on-collision", type=int, default=3,
                   help="how many paraphrase variants to try before dropping a "
                        "fact whose canonical phrasing collides with base/eval")

    c = sub.add_parser("coverage", help="EVAL coverage report for an existing lesson bank")
    c.add_argument("--subset", required=True, help="e.g. random_lessonsfull / random_fullkg")

    args = ap.parse_args()
    config.ensure_dirs()
    if args.mode == "build":
        run_build(args)
    elif args.mode == "coverage":
        run_coverage(args)
    else:
        raise AssertionError(args.mode)


if __name__ == "__main__":
    main()
