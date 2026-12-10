"""Composition pilot — raise the inferred-to-atomic ratio phi with
NATURAL-FORMAT composed multi-hop lessons (pure SFT data augmentation).

Motivation: one account of limited composition after decomposed atomic-fact SFT
(Wang et al., "Grokked Transformers are Implicit Reasoners", NeurIPS 2024;
"Grokking in the Wild", ICML 2025) is that compositional generalization is
governed by phi = |composed multi-hop examples| / |atomic single-hop facts|,
not by coverage/data-size. Raw multi-hop data sits at phi well below the ~3.6
grokking threshold, and our existing DPD *lowers* phi further:

    base random.jsonl          composed=2000 atomic=1000  -> phi 2.00
    + random_lessons   (atomic) composed=2000 atomic=9855 -> phi 0.20   (worse!)
    + random_lessonsfull(atomic) composed=2000 atomic=26905-> phi 0.07   (worse!)

This builder instead ADDS composed multi-hop QA, raising phi. Two design choices
matter for transfer and rigor:

  * NATURAL FORMAT, not synthetic "follow r1 then r2": we reuse each real MetaQA
    multi-hop question's surface TEMPLATE and its gold relation-chain, then
    re-instantiate the chain with OTHER valid start entities and execute it on
    the KG to compute answers. Generated questions are the same form as the
    held-out test questions, so a gain reflects the chaining skill, not a
    format-specific shortcut. (Contrast: path2 uses a synthetic prompt.)

  * 2nd-HOP PRESENCE / leakage: every composed row chains r1->...->rk, so each
    constituent relation appears in a composed context (the literature's
    necessary condition). Generated questions are de-duplicated against the base
    subset AND against the fixed eval set (sample_eval_set seed=0), so we never
    teach a test instance — gains are generalization to unseen compositions.

Arms produced (target=expand at train time, like all DPD arms):
  build            base + composed multi-hop (raises phi)          -> <policy>_composed
  build --include-atomic   + constituent 1-hop atomic facts too    -> <policy>_composedatom
                           (the grokking recipe needs atomic facts present too,
                            but they are the phi denominator, so we add far more
                            composed than atomic to keep phi high)

phi accounting (composed=hop>=2 rows, atomic=hop==1 rows) is printed for every
output so the knob is visible.

  python src/metaqa_composition.py build --policy random --tag composed \
      --source pool --per-q 8 --target-phi 6
  python src/metaqa_composition.py build --policy random --tag composedatom \
      --source pool --per-q 8 --include-atomic --target-phi 6
  python src/metaqa_composition.py phi --subset random_composed   # just report phi
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zlib
from collections import Counter, defaultdict

import config

BRACKET = re.compile(r"\[(.+?)\]")

# 1-hop atomic templates (mirrors augment.lesson_qa): ask about the chain's head.
ATOMIC_ANS_IS_ATTR = {     # forward edge "<movie> <rel> <ans>": ask about the movie
    "starred_actors": "who acted in {n}",
    "directed_by": "who directed {n}",
    "written_by": "who wrote {n}",
    "release_year": "what year was {n} released",
    "in_language": "what language is {n} in",
    "has_genre": "what genre is {n}",
    "has_tags": "what words describe {n}",
    "has_imdb_rating": "what is the imdb rating of {n}",
    "has_imdb_votes": "how many imdb votes does {n} have",
}
ATOMIC_ANS_IS_MOVIE = {    # reverse edge "<ans movie> <rel> <nbr>": ask which movie
    "starred_actors": "which movie starred {n}",
    "directed_by": "which movie was directed by {n}",
    "written_by": "which movie was written by {n}",
    "release_year": "which movie was released in {n}",
    "in_language": "which movie is in {n}",
    "has_genre": "which movie is a {n} film",
    "has_tags": "which movie is described by {n}",
    "has_imdb_rating": "which movie has an imdb rating of {n}",
    "has_imdb_votes": "which movie has {n} imdb votes",
}


# Paraphrase templates (variant 0 == augment.py's canonical phrasing, so a para
# bank is a strict surface-form diversification of the existing lesson bank).
# Physics-of-LMs 3.1 (arXiv 2309.14316): knowledge becomes extractable only when
# seen in DIVERSE surface forms during acquisition; diversity (not exposure count)
# is the controlling variable. This is a COVERAGE/extractability lever (single-hop),
# NOT a composition lever.
PARA_ATTR = {     # ask about the movie {n}; answers are the attribute
    "starred_actors": ["who acted in {n}", "name an actor in {n}", "who starred in the film {n}"],
    "directed_by": ["who directed {n}", "who was the director of {n}", "name the director of the film {n}"],
    "written_by": ["who wrote {n}", "who was the writer of {n}", "name a screenwriter of {n}"],
    "release_year": ["what year was {n} released", "when was {n} released", "in what year did {n} come out"],
    "in_language": ["what language is {n} in", "in what language is {n}", "what is the original language of {n}"],
    "has_genre": ["what genre is {n}", "what kind of film is {n}", "what type of movie is {n}"],
    "has_tags": ["what words describe {n}", "what tags apply to {n}", "give a descriptive tag for {n}"],
    "has_imdb_rating": ["what is the imdb rating of {n}", "what imdb rating does {n} have", "how is {n} rated on imdb"],
    "has_imdb_votes": ["how many imdb votes does {n} have", "what is the imdb vote count of {n}", "how many votes did {n} get on imdb"],
}
PARA_MOVIE = {    # ask about the attribute {n}; answers are movies
    "starred_actors": ["which movie starred {n}", "what films did {n} act in", "name a movie featuring {n}"],
    "directed_by": ["which movie was directed by {n}", "what films did {n} direct", "name a film directed by {n}"],
    "written_by": ["which movie was written by {n}", "what films did {n} write", "name a film written by {n}"],
    "release_year": ["which movie was released in {n}", "what film came out in {n}", "name a movie from {n}"],
    "in_language": ["which movie is in {n}", "name a film in {n}", "what movie is in the {n} language"],
    "has_genre": ["which movie is a {n} film", "name a {n} movie", "what film is in the {n} genre"],
    "has_tags": ["which movie is described by {n}", "what film has the tag {n}", "name a movie tagged {n}"],
    "has_imdb_rating": ["which movie has an imdb rating of {n}", "what film is rated {n} on imdb", "name a movie with imdb rating {n}"],
    "has_imdb_votes": ["which movie has {n} imdb votes", "what film has {n} votes on imdb", "name a movie with {n} imdb votes"],
}


def norm_q(s: str) -> str:
    return " ".join(str(s).strip().lower().split())


def _tmpl_split(t: str) -> tuple[str, str]:
    pre, _, suf = t.partition("{n}")
    return pre.lower(), suf.lower()


def recover_entity(rel: str, question: str) -> tuple[str | None, str | None]:
    """Recover (direction, entity) from a canonical lesson question by matching the
    fixed prefix/suffix of variant-0 templates (augment.py phrasing)."""
    ql = question.lower()
    for direction, mp in (("attr", PARA_ATTR), ("movie", PARA_MOVIE)):
        canon = mp.get(rel)
        if not canon:
            continue
        pre, suf = _tmpl_split(canon[0])
        if ql.startswith(pre) and ql.endswith(suf) and len(question) >= len(pre) + len(suf):
            n = question[len(pre): len(question) - len(suf)] if suf else question[len(pre):]
            return direction, n
    return None, None


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_rows(path, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def phi_of(rows) -> tuple[int, int, float]:
    composed = sum(1 for r in rows if int(r.get("hop", 0)) >= 2)
    atomic = sum(1 for r in rows if int(r.get("hop", 0)) == 1)
    return composed, atomic, composed / max(1, atomic)


def chain_sig(path) -> tuple:
    """Relation-chain signature of a sample path: ((rel, rev), ...)."""
    return tuple((str(tr[1]), bool(tr[2])) for tr in path)


def dominant_chain(paths) -> tuple | None:
    """The single relation-chain a question uses; None if its gold paths
    disagree (ambiguous multi-chain question — skip to keep instances clean)."""
    if not paths:
        return None
    sigs = Counter(chain_sig(p) for p in paths)
    top, n = sigs.most_common(1)[0]
    # require a clear majority and a uniform chain length
    if n / sum(sigs.values()) < 0.6:
        return None
    if any(len(s) != len(top) for s in sigs):
        return None
    return top


def build_start_index(g) -> dict[tuple, list[str]]:
    """(rel, rev) -> sorted nodes that have such an outgoing edge (valid chain
    starts). Same node type as any topic that opens the chain with this edge."""
    idx: dict[tuple, set] = defaultdict(set)
    for u, _v, a in g.edges(data=True):
        idx[(a.get("kind"), bool(a.get("rev", False)))].add(u)
    return {k: sorted(v) for k, v in idx.items()}


def execute_chain(g, start: str, chain: tuple, ans_cap: int, q_lower: str) -> list[str]:
    cur = {start}
    for rel, rev in chain:
        nxt = set()
        for node in cur:
            for _, tail, a in g.out_edges(node, data=True):
                if a.get("kind") == rel and bool(a.get("rev", False)) == rev:
                    nxt.add(tail)
        cur = nxt
        if not cur:
            return []
    out = [a for a in sorted(map(str, cur)) if str(a).lower() not in q_lower]
    return out[:ans_cap]


def atomic_rows_for_chain(g, start: str, chain: tuple, ans_cap: int, seen: set,
                          tag: str, base_idx: int) -> list[dict]:
    """Constituent 1-hop atomic facts traversed by this chain instance (so the
    facts also exist in lower layers, alongside their composed use)."""
    rows, cur = [], {start}
    for rel, rev in chain:
        nxt = set()
        for node in cur:
            tmpl = (ATOMIC_ANS_IS_MOVIE if rev else ATOMIC_ANS_IS_ATTR).get(rel)
            answers = sorted({t for _, t, a in g.out_edges(node, data=True)
                              if a.get("kind") == rel and bool(a.get("rev", False)) == rev})
            for _, t, a in g.out_edges(node, data=True):
                if a.get("kind") == rel and bool(a.get("rev", False)) == rev:
                    nxt.add(t)
            if tmpl is None or not answers:
                continue
            q = tmpl.format(n=node)
            ql = norm_q(q)
            answers = [x for x in answers if str(x).lower() not in ql][:ans_cap]
            if not answers or ql in seen:
                continue
            seen.add(ql)
            rows.append({"qid": f"{tag}atom{base_idx + len(rows)}", "hop": 1,
                         "rel": rel, "question": q, "answers": answers})
        cur = nxt
    return rows


def run_build(args) -> None:
    from load_metaqa import load_graph, load_qa
    from eval_metaqa import sample_eval_set

    print("[comp] loading graph + qa_train + aligned + eval set...", file=sys.stderr)
    g = load_graph()
    start_idx = build_start_index(g)

    qa_train = {r["qid"]: r for r in load_qa("train")}
    aligned = {r["qid"]: r for r in load_jsonl(config.ALIGN_DIR / "aligned_train.jsonl")}

    base_rows = load_jsonl(config.SELECTION_DIR / f"{args.policy}.jsonl")

    # leakage / dedup guards
    seen = {norm_q(r["question"]) for r in base_rows}              # never re-emit a base row
    eval_q = {norm_q(r["question"]) for r in sample_eval_set(600, seed=0)}
    seen |= eval_q
    n_eval_blocked = 0

    # source questions whose chain we re-instantiate
    if args.source == "pool":
        src_qids = [q for q, r in qa_train.items() if r["hop"] >= 2]
    else:
        src_qids = [r["qid"] for r in base_rows if int(r.get("hop", 0)) >= 2]

    # phi target: stop adding composed rows once (base_composed+new)/atomic >= target
    base_composed, base_atomic, _ = phi_of(base_rows)
    composed_rows, atomic_rows = [], []
    atomic_seen: set = set(seen)        # inherit base+eval guard so atomic facts never leak the eval set
    rel_hist, chain_len_hist = Counter(), Counter()
    used_templates = set()

    def cur_phi() -> float:
        atom = base_atomic + len(atomic_rows)
        return (base_composed + len(composed_rows)) / max(1, atom)

    for qid in src_qids:
        if args.target_phi and cur_phi() >= args.target_phi:
            break
        rec = qa_train.get(qid)
        ali = aligned.get(qid)
        if not rec or not ali:
            continue
        chain = dominant_chain(ali.get("sample_paths") or [])
        if chain is None or len(chain) < 2:          # only genuine multi-hop chains
            continue
        m = BRACKET.search(rec["question_raw"])
        if not m:
            continue
        template = (BRACKET.sub("[E]", rec["question_raw"]), chain)
        if template in used_templates and args.unique_templates:
            continue
        used_templates.add(template)

        candidates = start_idx.get(chain[0], [])
        if not candidates:
            continue
        # deterministic (stable across processes) but qid-varied ordering so
        # different sources pick different fillers — builtin hash() is per-process
        # randomized, so use crc32 for reproducible subsets.
        order = sorted(candidates, key=lambda s: zlib.crc32(f"{qid}\t{s}".encode()))
        added = 0
        for start in order:
            if added >= args.per_q:
                break
            q_text = (rec["question_raw"][:m.start()] + str(start)
                      + rec["question_raw"][m.end():]).replace("[", "").replace("]", "")
            ql = norm_q(q_text)
            if ql in seen:
                if ql in eval_q:
                    n_eval_blocked += 1
                continue
            answers = execute_chain(g, start, chain, args.ans_cap, ql)
            if len(answers) < args.min_answers:
                continue
            seen.add(ql)
            composed_rows.append({"qid": f"{args.tag}cmp{len(composed_rows)}",
                                  "hop": len(chain), "rel": "/".join(f"{r}{'^-1' if v else ''}"
                                                                     for r, v in chain),
                                  "question": q_text, "answers": answers})
            rel_hist["/".join(f"{r}{'^-1' if v else ''}" for r, v in chain)] += 1
            chain_len_hist[len(chain)] += 1
            added += 1
            if args.include_atomic:
                atomic_rows.extend(
                    atomic_rows_for_chain(g, start, chain, args.ans_cap, atomic_seen,
                                          args.tag, len(atomic_rows)))
        if args.max_composed and len(composed_rows) >= args.max_composed:
            break

    out_rows = base_rows + composed_rows + atomic_rows
    out = config.SELECTION_DIR / f"{args.policy}_{args.tag}.jsonl"
    write_rows(out, out_rows)

    comp, atom, phi = phi_of(out_rows)
    n_ans = [len(r["answers"]) for r in composed_rows]
    print(f"[comp] wrote {out}", file=sys.stderr)
    print(f"[comp] rows: {len(base_rows)} base + {len(composed_rows)} composed"
          f" + {len(atomic_rows)} atomic = {len(out_rows)}")
    print(f"[comp] PHI = composed/atomic = {comp}/{atom} = {phi:.2f}"
          f"  (base subset was {base_composed}/{base_atomic} = {base_composed/max(1,base_atomic):.2f})")
    print(f"[comp] source={args.source} per_q={args.per_q} target_phi={args.target_phi}"
          f" templates_used={len(used_templates)} eval-collisions-blocked={n_eval_blocked}")
    print(f"[comp] composed chain lengths {dict(chain_len_hist)} | "
          f"answers/composed mean {sum(n_ans)/max(1,len(n_ans)):.2f}")
    print(f"[comp] top composed chains {dict(rel_hist.most_common(8))}")
    print("=== sample composed ===")
    for r in composed_rows[:6]:
        print(f"- [{r['hop']}hop {r['rel']}] {r['question']} -> "
              f"{r['answers'][:3]}{'...' if len(r['answers']) > 3 else ''}")


def run_paraphrase(args) -> None:
    """Surface-form diversification (extractability lever, Physics-of-LMs 3.1):
    expand each atomic #les lesson into K phrasings of the SAME fact. Row-matched
    to random_lessonsfull (≈26k) so the comparison is diversity-of-phrasing (same
    facts, K forms) vs diversity-of-facts (more facts, 1 form)."""
    from eval_metaqa import sample_eval_set

    src = load_jsonl(config.SELECTION_DIR / f"{args.in_subset}.jsonl")
    base = [r for r in src if "#les" not in str(r.get("qid", ""))]
    lessons = [r for r in src if "#les" in str(r.get("qid", ""))]

    seen = {norm_q(r["question"]) for r in base}
    seen |= {norm_q(r["question"]) for r in sample_eval_set(600, seed=0)}

    out_lessons, n_recovered, n_variants = [], 0, 0
    for r in lessons:
        rel = r.get("rel", "")
        direction, n = recover_entity(rel, r["question"])
        if direction and n is not None:
            n_recovered += 1
            templates = (PARA_ATTR if direction == "attr" else PARA_MOVIE).get(rel, [])
            cands = [t.format(n=n) for t in templates[:args.variants]]
        else:
            cands = [r["question"]]                 # un-recoverable: keep original only
        for k, q in enumerate(cands):
            ql = norm_q(q)
            if ql in seen:
                continue
            seen.add(ql)
            out_lessons.append({**r, "qid": f"{r['qid']}p{k}", "question": q})
            n_variants += 1

    out_rows = base + out_lessons
    out = config.SELECTION_DIR / f"{args.in_subset}_para.jsonl"
    write_rows(out, out_rows)
    comp, atom, phi = phi_of(out_rows)
    print(f"[para] wrote {out}", file=sys.stderr)
    print(f"[para] {len(lessons)} source lessons -> {len(out_lessons)} variant rows "
          f"(recovered direction for {n_recovered}/{len(lessons)}; {args.variants} variants/fact)")
    print(f"[para] total rows {len(out_rows)} = {len(base)} base + {len(out_lessons)} para-lessons"
          f"  | phi={phi:.2f} (coverage arm — phi is not the point here)")
    print("=== sample paraphrase sets ===")
    shown = set()
    for r in out_lessons[:60]:
        sid = r["qid"].rsplit("p", 1)[0]
        if sid in shown:
            continue
        shown.add(sid)
        variants = [x["question"] for x in out_lessons if x["qid"].rsplit("p", 1)[0] == sid]
        if len(variants) > 1:
            print(f"- {variants}  -> {r['answers'][:2]}")
        if len(shown) >= 4:
            break


def _eval_cover_paths(hop: int, per_q: int):
    """For each EVAL test question of the given hop, enumerate gold-reaching paths
    (topic -> bridge -> ... -> gold) over the KG so the question's bridging facts can
    be made to co-occur. Fair vs lessonsfull (which injects the same facts SEPARATELY)
    and question-level deduped (the test Q->A mapping is never shown). Returns
    (path_groups, n_covered, n_total). hop=2 only (the diagnostic covers two-hop questions)."""
    from align import link
    from load_metaqa import load_graph, load_name_index
    from eval_metaqa import sample_eval_set

    g = load_graph()
    name_index = load_name_index()
    groups, n_cov, n_tot = [], 0, 0
    for r in sample_eval_set(600, seed=0):
        if int(r.get("hop", 0)) != hop:
            continue
        n_tot += 1
        topics = sorted(n for n in link(name_index, r.get("topic_entity", "")) if n in g)
        golds = set()
        for a in r.get("answers", []):
            golds.update(n for n in link(name_index, a) if n in g)
        golds = sorted(golds)                                 # sorted → reproducible path selection
        if not topics or not golds:
            continue
        paths = []
        for topic in topics:
            for _, bridge, a1 in g.out_edges(topic, data=True):   # topic -e1-> bridge
                for gold in golds:                                # bridge -e2-> gold ?
                    ed = g.get_edge_data(bridge, gold)
                    if not ed:
                        continue
                    for a2 in ed.values():
                        if bridge == gold or topic == bridge:
                            continue
                        paths.append([[topic, a1.get("kind"), bool(a1.get("rev", False)), bridge],
                                      [bridge, a2.get("kind"), bool(a2.get("rev", False)), gold]])
                        break
                    if len(paths) >= per_q:
                        break
                if len(paths) >= per_q:
                    break
            if len(paths) >= per_q:
                break
        if paths:
            n_cov += 1
            groups.append((r["qid"], paths))
    return groups, n_cov, n_tot


def run_cooccur(args) -> None:
    """Co-occurrence lever (Balesni et al. Finding 3/4): latent two-hop succeeds when
    the two bridging facts appear in the SAME training sequence (vs separate docs).
    This is mechanistically distinct from phi (which raises the ratio of INDEPENDENT
    composed examples and failed): here we put (e1-r1->e2) and (e2-r2->e3) — sharing
    the bridge e2 — into ONE decoupled knowledge row.

      --separated writes the matched control (..._cooccsep[cov]): the SAME verbalized
      facts, SAME declarative format, but each edge as its OWN row (not co-occurring).
      --cover-eval enumerates gold-reaching paths from the EVAL topic entities so ~100%
      of test 2-hop questions have their bridging facts co-occur (the powered retest);
      else mines the train pool/subset (the default). Distinct from the kgexpl arm
      (explanation=>answer CRUTCH); these are standalone knowledge rows.
    """
    from augment import verbalize_triple

    base_rows = load_jsonl(config.SELECTION_DIR / f"{args.policy}.jsonl")
    cover = None
    if args.cover_eval:
        path_groups, n_cov, n_tot = _eval_cover_paths(args.cover_hop, args.per_q)
        cover = (n_cov, n_tot)
        tagbase = "cooccurcov"
    else:
        aligned = {r["qid"]: r for r in load_jsonl(config.ALIGN_DIR / "aligned_train.jsonl")}
        if args.source == "pool":
            src_qids = [q for q, r in aligned.items() if int(r.get("hop", 0)) >= 2]
        else:
            src_qids = [r["qid"] for r in base_rows if int(r.get("hop", 0)) >= 2]
        path_groups = [(q, ((aligned.get(q) or {}).get("sample_paths") or [])[:args.per_q])
                       for q in src_qids]
        tagbase = "cooccur"

    CO_PROMPT = "Recall related movie facts."
    SEP_PROMPT = "Recall a movie fact."
    rows, seen, n_paths = [], set(), 0
    for gid, paths in path_groups:
        for path in paths:
            if len(path) < 2:
                continue
            sents = []
            for tr in path:
                s = verbalize_triple(list(tr))
                if s not in sents:
                    sents.append(s)
            if len(sents) < 2:                       # need a genuine bridge co-occurrence
                continue
            if args.separated:
                for s in sents:
                    if s in seen:
                        continue
                    seen.add(s)
                    rows.append({"qid": f"{gid}#csep{len(rows)}", "hop": 1,
                                 "question": SEP_PROMPT, "answers": [s]})
            else:
                passage = " ".join(sents)
                if passage in seen:
                    continue
                seen.add(passage)
                rows.append({"qid": f"{gid}#cooc{len(rows)}", "hop": 2,
                             "question": CO_PROMPT, "answers": [passage]})
            n_paths += 1
        if not args.cover_eval and args.max_paths and n_paths >= args.max_paths:
            break

    tag = (("cooccsepcov" if args.cover_eval else "cooccsep") if args.separated else tagbase)
    out = config.SELECTION_DIR / f"{args.policy}_{tag}.jsonl"
    write_rows(out, base_rows + rows)
    print(f"[cooccur] wrote {out}", file=sys.stderr)
    print(f"[cooccur] mode={tag} cover_eval={args.cover_eval} per_q={args.per_q} "
          f"from {n_paths} paths -> {len(rows)} rows ({len(base_rows)} base + {len(rows)})")
    if cover:
        print(f"[cooccur] EVAL hop-{args.cover_hop} coverage: {cover[0]}/{cover[1]} "
              f"questions now have co-occurring bridging facts ({cover[0]/max(1,cover[1]):.0%})")
    print("=== sample rows ===")
    for r in rows[:5]:
        print(f"- Q: {r['question']}  A: {r['answers'][0][:140]}")


def run_reverse(args) -> None:
    """Reversal augmentation (Reversal Curse fix): for every atomic fact taught in
    one direction, also teach the OTHER direction with its full KG answer set, so a
    fact learned as "who acted in M -> A" is also learned as "which movie starred A
    -> [...M...]". An earlier diagnostic showed reverse-only-taught facts get only
    +0.046 vs same-direction +0.130 — i.e. the lessons are NOT effectively bidirectional
    and the reversal curse is active. This closes that gap. Combine with full-FT for the
    'strong-implantation' test of whether per-hop recall (recall^k) bounds multi-hop."""
    from load_metaqa import load_graph
    from eval_metaqa import sample_eval_set

    g = load_graph()
    src = load_jsonl(config.SELECTION_DIR / f"{args.in_subset}.jsonl")
    base = [r for r in src if "#les" not in str(r.get("qid", ""))]
    lessons = [r for r in src if "#les" in str(r.get("qid", ""))]
    seen = {norm_q(r["question"]) for r in (base + lessons)}
    seen |= {norm_q(r["question"]) for r in sample_eval_set(600, seed=0)}   # never teach a test question

    rev_rows, n_rec = [], 0
    for r in lessons:
        rel = r.get("rel", "")
        d, _e = recover_entity(rel, r["question"])
        if d is None:
            continue
        n_rec += 1
        rev_rev = not (d == "movie")          # opposite orientation to the original lesson
        rev_tmpl = (PARA_MOVIE if d == "attr" else PARA_ATTR).get(rel)
        if not rev_tmpl:
            continue
        for a in r["answers"]:                # each answer becomes the head of a reverse fact
            q = rev_tmpl[0].format(n=a)
            ql = norm_q(q)
            if ql in seen:
                continue
            ans = sorted({str(t) for _, t, e in g.out_edges(a, data=True)
                          if e.get("kind") == rel and bool(e.get("rev", False)) == rev_rev})
            ans = [x for x in ans if x.lower() not in ql][:args.ans_cap]
            if not ans:
                continue
            seen.add(ql)
            rev_rows.append({"qid": f"{r['qid']}rev{len(rev_rows)}", "hop": 1,
                             "rel": rel, "question": q, "answers": ans})

    out_rows = base + lessons + rev_rows
    out = config.SELECTION_DIR / f"{args.in_subset}_rev.jsonl"
    write_rows(out, out_rows)
    print(f"[reverse] wrote {out}", file=sys.stderr)
    print(f"[reverse] {len(lessons)} lessons (recovered {n_rec}) -> +{len(rev_rows)} reverse-direction lessons")
    print(f"[reverse] total {len(out_rows)} = {len(base)} base + {len(lessons)} fwd + {len(rev_rows)} rev")
    print("=== sample reverse lessons ===")
    for r in rev_rows[:5]:
        print(f"- {r['question']} -> {r['answers'][:3]}")


def run_phi(args) -> None:
    rows = load_jsonl(config.SELECTION_DIR / f"{args.subset}.jsonl")
    comp, atom, phi = phi_of(rows)
    print(f"{args.subset}: composed(hop>=2)={comp} atomic(hop==1)={atom} "
          f"phi={phi:.2f} total={len(rows)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)

    b = sub.add_parser("build", help="base + natural-format composed multi-hop lessons (raise phi)")
    b.add_argument("--policy", default="random")
    b.add_argument("--tag", required=True, help="output suffix, e.g. composed / composedatom")
    b.add_argument("--source", choices=["subset", "pool"], default="pool",
                   help="re-instantiate chains from the subset's own multi-hop Qs or the whole train pool")
    b.add_argument("--per-q", type=int, default=8, help="composed instances generated per source question")
    b.add_argument("--ans-cap", type=int, default=8)
    b.add_argument("--min-answers", type=int, default=1)
    b.add_argument("--target-phi", type=float, default=6.0,
                   help="stop adding composed rows once composed/atomic reaches this (0=unbounded)")
    b.add_argument("--max-composed", type=int, default=0, help="hard cap on composed rows (0=off)")
    b.add_argument("--include-atomic", action="store_true",
                   help="also append the chains' constituent 1-hop atomic facts (lowers phi)")
    b.add_argument("--unique-templates", action="store_true",
                   help="at most one source question per (template, chain) — more entity diversity")

    pp = sub.add_parser("paraphrase", help="diversify an atomic lesson bank into K surface forms (extractability lever)")
    pp.add_argument("--in-subset", required=True, help="lesson bank to diversify, e.g. random_lessons")
    pp.add_argument("--variants", type=int, default=3, help="surface phrasings per fact (incl. canonical)")

    cc = sub.add_parser("cooccur", help="co-occurrence lever: both bridging facts in ONE decoupled knowledge row (Balesni 3/4)")
    cc.add_argument("--policy", default="random")
    cc.add_argument("--source", choices=["subset", "pool"], default="pool")
    cc.add_argument("--per-q", type=int, default=3, help="co-occurrence paths per source question")
    cc.add_argument("--max-paths", type=int, default=5000, help="cap source paths covered (pool/subset mode only)")
    cc.add_argument("--separated", action="store_true",
                    help="matched control: same facts/format but each edge a SEPARATE row (writes _cooccsep[cov])")
    cc.add_argument("--cover-eval", action="store_true",
                    help="powered retest: enumerate gold-reaching paths from EVAL topic entities so ~100%% of "
                         "test questions' bridging facts co-occur (writes _cooccurcov)")
    cc.add_argument("--cover-hop", type=int, default=2, choices=[2],
                    help="which eval hop to cover (2-hop only)")

    rv = sub.add_parser("reverse", help="reversal augmentation: add the opposite-direction lesson for every fact")
    rv.add_argument("--in-subset", required=True, help="lesson bank to bidirectionalize, e.g. random_lessons")
    rv.add_argument("--ans-cap", type=int, default=8)

    p = sub.add_parser("phi", help="report composed/atomic ratio of an existing subset")
    p.add_argument("--subset", required=True)

    args = ap.parse_args()
    config.ensure_dirs()
    if args.mode == "build":
        run_build(args)
    elif args.mode == "paraphrase":
        run_paraphrase(args)
    elif args.mode == "cooccur":
        run_cooccur(args)
    elif args.mode == "reverse":
        run_reverse(args)
    elif args.mode == "phi":
        run_phi(args)
    else:
        raise AssertionError(args.mode)


if __name__ == "__main__":
    main()
