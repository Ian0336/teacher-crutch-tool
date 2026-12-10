"""Stage 6 — KG-based training-data augmentation.

Two modes:

  context (default, LEGACY — known-flawed):
    verbalize the question's gold connecting paths and prepend "Context: ..."
    to the INPUT question. Leaks the answer (it sits on the gold path) and
    mismatches the no-context eval. Kept only as a cautionary baseline.

  clarify (output-side clarification distillation):
    for each gold answer (cap 8, mirroring target=all), pick ONE discriminating
    KG fact — an edge of the answer entity that does NOT touch the topic nodes —
    verbalize all facts in answer order, and store the string in a new `clarify`
    field. question/answers are NEVER touched (no input leakage, no train/test
    mismatch). sft_train --target clarify composes
        "<clarify> => a1 | a2 | ..."
    so the model internalizes clarification reasoning and answers closed-book.
    --corrupt-facts writes the content-control twin (<policy>_clarifybad):
    same answers, same relations, same length — but each fact's non-answer
    endpoint is swapped for a plausible-but-FALSE one. Tests whether grounded
    content matters or long structured output alone explains any gain.
    Prints tree-degeneracy stats: clause coverage, discriminator
    diversity, length budget.

  python src/augment.py --policy composite_high                       # context
  python src/augment.py --mode clarify --policy random                # clarify arm
  python src/augment.py --mode clarify --policy random --corrupt-facts  # control

  kgexpl:
    KG-SFT-like arm. Keep the original closed-book QA row untouched, but add a
    `kg_explain` field derived from the gold KG paths. sft_train --target kgexpl
    trains a multitask mixture: answer-only expanded rows plus explanation=>answer
    rows under an explanation-specific prompt.

  boundary:
    Answer-set boundary arm. Keep the original QA row untouched, but add
    same-type hard negatives from the KG in `hard_negatives` and a compact
    `boundary` string. sft_train --target boundary trains answer-only expanded
    rows plus boundary=>answer rows.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter

import config

# canonical orientation is always (movie, relation, attribute)
TEMPLATES = {
    "directed_by": "{m} was directed by {a}.",
    "written_by": "{m} was written by {a}.",
    "starred_actors": "{m} starred {a}.",
    "release_year": "{m} was released in {a}.",
    "in_language": "{m} is in {a}.",
    "has_tags": "{m} has the tag {a}.",
    "has_genre": "{m} is a {a} film.",
    "has_imdb_rating": "{m} has an IMDb rating of {a}.",
    "has_imdb_votes": "{m} has {a} IMDb votes.",
}


def verbalize_triple(tr: list) -> str:
    head, kind, rev, tail = tr
    movie, attr = (tail, head) if rev else (head, tail)
    tmpl = TEMPLATES.get(kind, "{m} is related to {a} via " + kind + ".")
    return tmpl.format(m=movie, a=attr)


def build_narrative(sample_paths: list, max_sentences: int = 8) -> str:
    seen = set()
    sents = []
    for path in sample_paths:
        for tr in path:
            s = verbalize_triple(tr)
            if s not in seen:
                seen.add(s)
                sents.append(s)
            if len(sents) >= max_sentences:
                break
        if len(sents) >= max_sentences:
            break
    return " ".join(sents)


def build_path_explanation(sample_paths: list, max_sentences: int = 8) -> str:
    narr = build_narrative(sample_paths, max_sentences=max_sentences)
    return f"Relevant KG facts: {narr}" if narr else ""


def _load_aligned(fields: tuple[str, ...]) -> dict[str, dict]:
    idx = {}
    with open(config.ALIGN_DIR / "aligned_train.jsonl", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            idx[a["qid"]] = {k: a.get(k) for k in fields}
    return idx


def run_kgexpl(args) -> None:
    aligned = _load_aligned(("sample_paths",))
    src = config.SELECTION_DIR / f"{args.policy}.jsonl"
    out = config.SELECTION_DIR / f"{args.policy}_kgexpl.jsonl"
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]

    n_with = 0
    lens = []
    samples = []
    with open(out, "w", encoding="utf-8") as fout:
        for r in rows:
            expl = build_path_explanation(
                (aligned.get(r["qid"]) or {}).get("sample_paths") or [],
                max_sentences=args.max_sentences,
            )
            if expl:
                n_with += 1
                lens.append(len(expl))
            r["kg_explain"] = expl
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            if expl and len(samples) < 3:
                samples.append((r["question"], expl, r["answers"][:3]))

    lens_sorted = sorted(lens)
    p95 = lens_sorted[int(0.95 * (len(lens_sorted) - 1))] if lens_sorted else 0
    mean = statistics.mean(lens) if lens else 0
    print(f"[kgexpl] wrote {out} ({len(rows)} rows, {n_with} with explanations)",
          file=sys.stderr)
    print("\n=== kgexpl report ===")
    print(f"coverage: {n_with}/{len(rows)} = {n_with/max(1,len(rows)):.3f}")
    print(f"explanation length chars: mean {mean:.0f} | p95 {p95}")
    print("\n=== sample explanations ===")
    for q, e, a in samples:
        print(f"- Q: {q}\n  E: {e[:360]}\n  A: {a}\n")


# ---------------------------------------------------------------------------
# clarify mode: per-answer discriminating facts, output-side
# ---------------------------------------------------------------------------
def _pick_fact(g, node: str, banned: set, used_rels: set, avoid_text: str | None = None):
    """Deterministic discriminating fact for an answer node: an incident edge whose
    other endpoint is not a topic node, preferring relations unused in this tree
    (diversity), then a stable lexicographic order. avoid_text (split mode): skip
    endpoints that contain the answer surface — an answer-naming endpoint in an
    INPUT-side condition would leak the answer."""
    low = avoid_text.lower() if avoid_text else None
    cands = []
    for _, nbr, a in g.out_edges(node, data=True):
        if nbr in banned:
            continue
        if low and low in str(nbr).lower():
            continue
        cands.append((a.get("kind", ""), bool(a.get("rev", False)), nbr))
    if not cands:
        return None
    cands.sort(key=lambda c: (c[0] in used_rels, c[0], str(c[2])))
    kind, rev, nbr = cands[0]
    return (node, kind, rev, nbr)


# ---------------------------------------------------------------------------
# split mode (user's design): input-side disambiguation — one ambiguous Q with
# answers a1..ak becomes k single-answer rows "Q (condition_i) -> a_i".
# Conditions are ANSWER-MASKED ("the one who starred in Y", never naming a_i).
# ---------------------------------------------------------------------------
# answer plays the canonical ATTRIBUTE role (rev=True: fact is "<nbr> <rel> <ans>")
COND_ANS_IS_ATTR = {
    "starred_actors": "the one who starred in {n}",
    "directed_by": "the one who directed {n}",
    "written_by": "the one who wrote {n}",
    "release_year": "the year {n} was released",
    "in_language": "the language of {n}",
    "has_tags": "the one that is a tag of {n}",
    "has_genre": "the genre of {n}",
    "has_imdb_rating": "the IMDb rating of {n}",
    "has_imdb_votes": "the IMDb vote count of {n}",
}
# answer plays the canonical MOVIE role (rev=False: fact is "<ans> <rel> <nbr>")
COND_ANS_IS_MOVIE = {
    "starred_actors": "the one starring {n}",
    "directed_by": "the one directed by {n}",
    "written_by": "the one written by {n}",
    "release_year": "the one released in {n}",
    "in_language": "the one in {n}",
    "has_tags": "the one tagged {n}",
    "has_genre": "the one that is a {n} film",
    "has_imdb_rating": "the one with IMDb rating {n}",
    "has_imdb_votes": "the one with {n} IMDb votes",
}


def verbalize_condition(tr) -> str:
    """Answer-masked condition for an answer-incident fact triple."""
    _, kind, rev, nbr = tr
    tmpl = (COND_ANS_IS_ATTR if rev else COND_ANS_IS_MOVIE).get(
        kind, "the one related to {n} via " + kind)
    return tmpl.format(n=nbr)


# ---------------------------------------------------------------------------
# aux mode (fourth cell — DECOUPLED knowledge addition, KG-SFT/GraphGen style):
# the same mined discriminating facts become STANDALONE 1-hop QA rows appended
# to the original subset. Nothing is coupled to existing examples' supervision,
# so the crutch-collapse hypothesis PREDICTS no harm here.
# ---------------------------------------------------------------------------
AUXQ_ANS_IS_ATTR = {     # fact "<nbr movie> <rel> <ans>": ask about the movie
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
AUXQ_ANS_IS_MOVIE = {    # fact "<ans movie> <rel> <nbr>": ask which movie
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


def aux_question(tr) -> str | None:
    _, kind, rev, nbr = tr
    tmpl = (AUXQ_ANS_IS_ATTR if rev else AUXQ_ANS_IS_MOVIE).get(kind)
    return tmpl.format(n=nbr) if tmpl else None


def run_aux(args) -> None:
    from align import link
    from load_metaqa import load_graph, load_name_index

    print("[aux] loading graph + name index + aligned topics...", file=sys.stderr)
    g = load_graph()
    name_index = load_name_index()
    aligned = _load_aligned(("topic_nodes",))

    src = config.SELECTION_DIR / f"{args.policy}.jsonl"
    out = config.SELECTION_DIR / f"{args.policy}_aux.jsonl"
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]

    aux_rows, seen, leak = [], set(), 0
    rel_hist = Counter()
    for r in rows:
        banned = set((aligned.get(r["qid"]) or {}).get("topic_nodes") or [])
        used_rels: set = set()
        for ans in r["answers"][:args.split_cap]:
            node = next((n for n in link(name_index, ans) if n in g), None)
            tr = _pick_fact(g, node, banned, used_rels, avoid_text=ans) if node else None
            if tr is None:
                continue
            used_rels.add(tr[1])
            q = aux_question(tr)
            if q is None:
                continue
            if ans.lower() in q.lower():
                leak += 1
                continue
            key = (q.lower(), ans.lower())
            if key in seen:
                continue
            seen.add(key)
            rel_hist[tr[1]] += 1
            aux_rows.append({"qid": f"{r['qid']}#aux{len(aux_rows)}", "hop": 1,
                             "question": q, "answers": [ans]})

    with open(out, "w", encoding="utf-8") as fout:
        for r in rows:                       # original subset, untouched
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        for r in aux_rows:                   # + decoupled fact lessons
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[aux] wrote {out} ({len(rows)} original + {len(aux_rows)} aux rows)", file=sys.stderr)
    print("\n=== aux report ===")
    print(f"aux pairs: {len(aux_rows)} (deduped) | leak-skipped: {leak} | answer-in-question: 0 by construction")
    print(f"relations: {dict(rel_hist.most_common())}")
    print("\n=== sample aux pairs ===")
    for r in aux_rows[:4]:
        print(f"- {r['question']}  ->  {r['answers'][0]}")


# ---------------------------------------------------------------------------
# lessons mode (DPD — Decoupled Path Distillation): decompose each MULTI-HOP
# question's gold reasoning paths into atomic 1-hop fact lessons, added as
# standalone rows. Relevant (the exact intermediate edges the questions need),
# decoupled (hypothesis: coupling governs harm), targetable (probe_lessons.py keeps
# only lessons the model fails — hypothesis: targeting governs gain).
# 1-hop questions are skipped: their single edge IS the original QA (x2 showed
# duplication hurts). Each lesson stores the FULL valid answer set (path tail
# first) so probing doesn't mistake "answered a different valid entity" for a
# knowledge gap, and target=expand exposes diverse true completions.
# ---------------------------------------------------------------------------
def lesson_qa(g, tr):
    """Path triple (head,kind,rev,tail) -> (question-about-head, valid answers)."""
    head, kind, rev, tail = tr
    tmpl = (AUXQ_ANS_IS_MOVIE if rev else AUXQ_ANS_IS_ATTR).get(kind)
    if tmpl is None:
        return None, None
    q = tmpl.format(n=head)
    if str(tail).lower() in q.lower():           # primary answer leaks into question
        return None, None
    valid = {t for _, t, a in g.out_edges(head, data=True)
             if a.get("kind") == kind and bool(a.get("rev", False)) == rev}
    answers = [tail] + sorted(t for t in valid if t != tail)
    answers = [t for t in answers if str(t).lower() not in q.lower()][:8]
    return q, answers


def run_lessons(args) -> None:
    from load_metaqa import load_graph

    print("[lessons] loading graph + aligned paths...", file=sys.stderr)
    g = load_graph()
    aligned = _load_aligned(("sample_paths",))

    src = config.SELECTION_DIR / f"{args.policy}.jsonl"
    full = args.lessons_source == "pool"
    out = config.SELECTION_DIR / f"{args.policy}_lessons{'full' if full else ''}.jsonl"
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]

    if full:   # mine from the WHOLE aligned pool (coverage-scaling test), not just the subset
        srcs = [{"qid": q, "hop": int(q[0])} for q in aligned]
    else:
        srcs = rows

    lessons, seen = [], set()
    rel_hist, src_q = Counter(), 0
    for r in srcs:
        if r["hop"] < 2:                          # 1-hop lesson == the QA itself; skip
            continue
        paths = (aligned.get(r["qid"]) or {}).get("sample_paths") or []
        added = 0
        for path in paths:
            for tr in path:
                if added >= args.lessons_cap:
                    break
                q, answers = lesson_qa(g, tr)
                if q is None or not answers or q.lower() in seen:
                    continue
                seen.add(q.lower())
                rel_hist[tr[1]] += 1
                lessons.append({"qid": f"{r['qid']}#les{len(lessons)}", "hop": 1,
                                "rel": tr[1], "question": q, "answers": answers})
                added += 1
            if added >= args.lessons_cap:
                break
        src_q += bool(added)

    with open(out, "w", encoding="utf-8") as fout:
        for r in rows:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        for r in lessons:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_ans = [len(r["answers"]) for r in lessons]
    print(f"[lessons] wrote {out} ({len(rows)} original + {len(lessons)} lesson rows)", file=sys.stderr)
    print("\n=== lessons report ===")
    print(f"lessons: {len(lessons)} (deduped) from {src_q} multi-hop questions "
          f"(cap {args.lessons_cap}/question)")
    print(f"valid answers per lesson: mean {sum(n_ans)/max(1,len(n_ans)):.2f}")
    print(f"relations: {dict(rel_hist.most_common())}")
    print("\n=== sample lessons ===")
    for r in lessons[:4]:
        print(f"- {r['question']}  ->  {r['answers'][:3]}{'...' if len(r['answers'])>3 else ''}")


def run_split(args) -> None:
    import random as _r
    from align import link
    from load_metaqa import load_graph, load_name_index

    print("[split] loading graph + name index + aligned topics...", file=sys.stderr)
    g = load_graph()
    name_index = load_name_index()
    aligned = _load_aligned(("topic_nodes",))
    rng = _r.Random(args.seed)

    src = config.SELECTION_DIR / f"{args.policy}.jsonl"
    out = config.SELECTION_DIR / f"{args.policy}_split{'bad' if args.shuffle_conditions else ''}.jsonl"
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]

    n_rows = n_cond = n_bare = 0
    leak = 0
    lens, samples = [], []
    with open(out, "w", encoding="utf-8") as fout:
        for r in rows:
            answers = r["answers"][:args.split_cap]      # mirror --expand-k=4 row counts
            banned = set((aligned.get(r["qid"]) or {}).get("topic_nodes") or [])
            used_rels: set = set()
            conds = []
            for ans in answers:
                node = next((n for n in link(name_index, ans) if n in g), None)
                tr = _pick_fact(g, node, banned, used_rels, avoid_text=ans) if node else None
                if tr is not None:
                    used_rels.add(tr[1])
                conds.append(verbalize_condition(tr) if tr is not None else None)
            if args.shuffle_conditions and len([c for c in conds if c]) > 1:
                # mismatch control: rotate conditions across this question's answers
                idx = [i for i, c in enumerate(conds) if c]
                rot = {i: conds[idx[(k + 1) % len(idx)]] for k, i in enumerate(idx)}
                conds = [rot.get(i, conds[i]) for i in range(len(conds))]
            for i, (ans, cond) in enumerate(zip(answers, conds)):
                if cond is None:
                    q_aug = r["question"]                # orphan -> bare expand-style row
                    n_bare += 1
                else:
                    q_aug = f"{r['question']} ({cond})"
                    n_cond += 1
                    if ans.lower() in cond.lower():
                        leak += 1
                fout.write(json.dumps({"qid": f"{r['qid']}#{i}", "hop": r["hop"],
                                       "question": q_aug, "answers": [ans]},
                                      ensure_ascii=False) + "\n")
                n_rows += 1
                lens.append(len(q_aug))
                if len(samples) < 3 and cond is not None and len(answers) >= 3:
                    samples.append((q_aug, ans))

    lens.sort()
    print(f"[split] wrote {out} ({n_rows} rows from {len(rows)} questions)", file=sys.stderr)
    print("\n=== split report ===")
    print(f"rows: {n_rows}  (conditioned {n_cond}, bare-fallback {n_bare} = {n_bare/max(1,n_rows):.3f})")
    print(f"answer-leak in condition: {leak}  (must be 0)")
    print(f"question length chars: median {lens[len(lens)//2]} | p95 {lens[int(0.95*(len(lens)-1))]}"
          f"  (max_in=96 tokens ≈ 380 chars budget)")
    print("\n=== sample rows ===")
    for q, a in samples:
        print(f"- {q}  ->  {a}")


def _role_pools(g) -> dict:
    """(kind, role) -> sorted endpoint candidates over canonical (fwd) edges;
    role 'movie' = canonical head, 'attr' = canonical tail."""
    pools: dict = {}
    for u, v, a in g.edges(data=True):
        if a.get("rev"):
            continue
        k = a.get("kind", "")
        pools.setdefault((k, "movie"), set()).add(u)
        pools.setdefault((k, "attr"), set()).add(v)
    return {key: sorted(s) for key, s in pools.items()}


def _answer_roles_from_paths(paths: list) -> list[tuple[str, str]]:
    counts = Counter()
    for path in paths:
        if not path:
            continue
        _, kind, rev, _ = path[-1]
        role = "movie" if rev else "attr"
        counts[(kind, role)] += 1
    return [key for key, _ in counts.most_common()]


def _hard_negatives(r: dict, aligned_rec: dict, pools: dict, cap: int) -> list[str]:
    import random as _r

    answers_low = {str(a).lower() for a in r.get("answers", [])}
    qlow = str(r.get("question", "")).lower()
    topic_low = {str(t).lower() for t in aligned_rec.get("topic_nodes") or []}
    roles = _answer_roles_from_paths(aligned_rec.get("sample_paths") or [])
    if not roles:
        return []
    rng = _r.Random(str(r.get("qid", "")))
    out = []
    seen = set()
    for role_key in roles:
        cands = list(pools.get(role_key, []))
        rng.shuffle(cands)
        for cand in cands:
            low = str(cand).lower()
            if low in answers_low or low in topic_low or low in qlow or low in seen:
                continue
            seen.add(low)
            out.append(str(cand))
            if len(out) >= cap:
                return out
    return out


def run_boundary(args) -> None:
    from load_metaqa import load_graph

    print("[boundary] loading graph + aligned paths...", file=sys.stderr)
    g = load_graph()
    pools = _role_pools(g)
    aligned = _load_aligned(("sample_paths", "topic_nodes"))

    src = config.SELECTION_DIR / f"{args.policy}.jsonl"
    out = config.SELECTION_DIR / f"{args.policy}_boundary.jsonl"
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]

    n_with = 0
    n_negs = []
    samples = []
    with open(out, "w", encoding="utf-8") as fout:
        for r in rows:
            a = aligned.get(r["qid"]) or {}
            negs = _hard_negatives(r, a, pools, cap=args.negative_cap)
            r["hard_negatives"] = negs
            if negs:
                n_with += 1
            n_negs.append(len(negs))
            pos = " | ".join(r.get("answers", [])[:args.cap])
            neg = " | ".join(negs)
            r["boundary"] = (
                f"Correct answer set: {pos}. "
                f"Similar but incorrect entities: {neg}."
            ) if negs else f"Correct answer set: {pos}."
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            if negs and len(samples) < 3:
                samples.append((r["question"], r["answers"][:4], negs[:4]))

    print(f"[boundary] wrote {out} ({len(rows)} rows, {n_with} with negatives)",
          file=sys.stderr)
    print("\n=== boundary report ===")
    print(f"negative coverage: {n_with}/{len(rows)} = {n_with/max(1,len(rows)):.3f}")
    print(f"negatives/question: mean {statistics.mean(n_negs):.2f} | "
          f"median {statistics.median(n_negs):.0f}")
    print("\n=== sample boundaries ===")
    for q, pos, neg in samples:
        print(f"- Q: {q}\n  + {pos}\n  - {neg}\n")


def _corrupt_fact(g, tr, pools: dict, rng):
    """Swap the fact's non-answer endpoint for a same-role node NOT actually
    connected to the answer via that relation (plausible-but-false)."""
    head, kind, rev, tail = tr
    role = "movie" if rev else "attr"        # the neighbor's canonical role
    pool = pools.get((kind, role), [])
    if not pool:
        return tr
    true_nbrs = {n for _, n, a in g.out_edges(head, data=True) if a.get("kind") == kind}
    for _ in range(8):
        cand = pool[rng.randrange(len(pool))]
        if cand != tail and cand not in true_nbrs:
            return (head, kind, rev, cand)
    return tr


def run_clarify(args) -> None:
    import random as _r
    from align import link
    from load_metaqa import load_graph, load_name_index

    print("[clarify] loading graph + name index + aligned topics...", file=sys.stderr)
    g = load_graph()
    name_index = load_name_index()
    aligned = _load_aligned(("topic_nodes",))
    pools = _role_pools(g) if args.corrupt_facts else None
    rng = _r.Random(args.seed)

    src = config.SELECTION_DIR / f"{args.policy}.jsonl"
    out = config.SELECTION_DIR / f"{args.policy}_clarify{'bad' if args.corrupt_facts else ''}.jsonl"
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]

    n_ans = n_clauses = n_orphan = n_kept = 0
    div, lens, rel_hist = [], [], Counter()
    samples = []
    with open(out, "w", encoding="utf-8") as fout:
        for r in rows:
            answers = r["answers"][:args.cap]
            banned = set((aligned.get(r["qid"]) or {}).get("topic_nodes") or [])
            used_rels: set = set()
            facts = []
            for ans in answers:
                node = next((n for n in link(name_index, ans) if n in g), None)
                tr = _pick_fact(g, node, banned, used_rels) if node else None
                if tr is None:
                    n_orphan += 1
                    continue
                if args.corrupt_facts:
                    tr2 = _corrupt_fact(g, tr, pools, rng)
                    if tr2 == tr:
                        n_kept += 1
                    tr = tr2
                used_rels.add(tr[1])
                rel_hist[tr[1]] += 1
                facts.append(tr)
            sents, seen = [], set()
            for tr in facts:
                s = verbalize_triple(list(tr))
                if s not in seen:
                    seen.add(s)
                    sents.append(s)
            clar = " ".join(sents)
            n_ans += len(answers)
            n_clauses += len(sents)
            div.append(len({(tr[1], tr[3]) for tr in facts}) / max(1, len(answers)))
            lens.append(len(clar) + sum(len(a) + 3 for a in answers))  # incl. enumeration
            r["clarify"] = clar
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            if len(samples) < 3 and len(answers) >= 3:
                samples.append((r["question"], f"{clar} => {' | '.join(answers)}"))

    lens_sorted = sorted(lens)
    p95 = lens_sorted[int(0.95 * (len(lens_sorted) - 1))] if lens_sorted else 0
    print(f"[clarify] wrote {out} ({len(rows)} rows)", file=sys.stderr)
    print("\n=== tree-degeneracy report ===")
    print(f"questions:                {len(rows)}")
    print(f"answers (capped {args.cap}):     {n_ans}")
    print(f"clause coverage:          {n_clauses}/{n_ans} = {n_clauses/max(1,n_ans):.3f}"
          f"  (orphans {n_orphan} = {n_orphan/max(1,n_ans):.3f})")
    print(f"discriminator diversity:  mean {statistics.mean(div):.3f} | median {statistics.median(div):.3f}"
          f"  (unique (rel,endpoint) pairs / answers; gate: median >= 0.5)")
    print(f"target length (chars):    mean {statistics.mean(lens):.0f} | p95 {p95}"
          f"  (~tokens p95 ≈ {p95//4}; max_out=192 budget)")
    if args.corrupt_facts:
        print(f"corrupt: kept-true (couldn't swap) {n_kept}/{n_clauses}")
    print(f"relations used: {dict(rel_hist.most_common())}")
    print("\n=== sample targets ===")
    for q, t in samples:
        print(f"- Q: {q}\n  T: {t[:400]}\n")


# ---------------------------------------------------------------------------
# disc mode: decoupled hard-negative discrimination rows
# ---------------------------------------------------------------------------
def _disc_question(q: str, options: list) -> str:
    return f"{q}\nChoose all correct answers from these options: " + " | ".join(options)


def run_disc(args) -> None:
    """Teach the model to pick the gold answers OUT of a candidate list that
    includes the POPULAR same-type distractors it falls back to (observed in a decoding probe:
    high-n failures emit a small set of globally-popular non-answers, and a gold
    member often sits right at the fallback's probability). Rows carry a #disc qid
    and a multi-answer selection target; the original QA rows are left UNTOUCHED,
    so a run is exactly expand-baseline + disc rows. This is NOT output-coupled
    (unlike boundary/clarify, which fold the hint into the answer the model must
    emit): the selection question is its own training population, the test QA rows
    stay answer-only — so there is no test-absent shortcut.

    Same-type distractors come from per-template gold pools (a question's bracketed
    topic masked → relation template → answers of that relation = same type). The
    popular shortlist (top of the frequency-ranked pool) is the model's fallback set.
    --disc-random-negs writes the content control (<policy>_discrand): distractors
    sampled uniformly from the template instead of the popular ones — isolates
    popularity-suppression from the bare selection format."""
    import re
    import random as _r
    from load_metaqa import load_qa

    rng = _r.Random(args.seed)
    bracket = re.compile(r"\[.*?\]")
    # per-template gold pools from the FULL train split (rich, frequency-ranked).
    # The subset rows (qid/question/answers only) carry no question_raw, so we
    # recover each relation template by joining qa_train on qid. Building the
    # disc subsets therefore needs the QA splits that src/load_metaqa.py writes.
    try:
        train_recs = load_qa("train")
    except FileNotFoundError:
        raise SystemExit(
            "[disc] needs data/metaqa/qa/qa_train.jsonl for relation templates. "
            "Run src/load_metaqa.py first, or build the disc subsets where the QA splits are "
            "and copy the resulting results/selection_runs/*_disc.jsonl.")
    tmpl_pool: dict = {}
    qraw: dict = {}
    for rec in train_recs:
        qraw[rec["qid"]] = rec.get("question_raw", rec["question"])
        t = bracket.sub("[E]", qraw[rec["qid"]])
        c = tmpl_pool.setdefault(t, Counter())
        for g in rec["answers"]:
            c[g] += 1
    tmpl_ranked = {t: [w for w, _ in c.most_common()] for t, c in tmpl_pool.items()}

    src = config.SELECTION_DIR / f"{args.policy}.jsonl"
    suffix = "discrand" if args.disc_random_negs else "disc"
    out = config.SELECTION_DIR / f"{args.policy}_{suffix}.jsonl"
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]

    n_disc, n_q, no_pool, samples = 0, 0, 0, []
    with open(out, "w", encoding="utf-8") as fout:
        for r in rows:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")    # original UNTOUCHED
        for r in rows:
            gold = r.get("answers") or []
            if len(gold) < args.disc_min_nans:
                continue
            t = bracket.sub("[E]", qraw.get(r["qid"], r["question"]))
            gold_set = set(gold)
            cands = [w for w in tmpl_ranked.get(t, []) if w not in gold_set]
            if not cands:
                no_pool += 1
                continue
            n_q += 1
            shortlist = cands if args.disc_random_negs else cands[:max(args.disc_distractors * 3, 12)]
            for k in range(args.disc_per_q):
                gpick = rng.sample(gold, min(args.disc_gold, len(gold)))
                npick = rng.sample(shortlist, min(args.disc_distractors, len(shortlist)))
                options = gpick + npick
                rng.shuffle(options)
                gold_in = [o for o in options if o in gold_set]
                fout.write(json.dumps(
                    {"qid": f"{r['qid']}#disc{k}",
                     "question": _disc_question(r["question"], options),
                     "answers": gold_in}, ensure_ascii=False) + "\n")
                n_disc += 1
                if len(samples) < 4:
                    samples.append((r["question"], options, gold_in))
    negkind = "RANDOM same-type" if args.disc_random_negs else "POPULAR same-type (fallbacks)"
    print(f"[disc] wrote {out} ({len(rows)} original + {n_disc} disc rows from {n_q} questions; "
          f"{no_pool} skipped no-pool)", file=sys.stderr)
    print(f"\n=== disc report (distractors = {negkind}) ===")
    for q, opts, a in samples:
        print(f"- Q: {q}\n  options: {opts}\n  => correct: {a}\n")


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="selection subset to augment")
    ap.add_argument("--mode", choices=["context", "clarify", "split", "aux", "lessons",
                                       "kgexpl", "boundary", "disc"], default="context",
                    help="context = legacy input-side narrative (leaky; cautionary only); "
                         "clarify = output-side per-answer discriminating facts; "
                         "split = input-side disambiguation: Q+condition_i -> a_i, one row "
                         "per answer (functional twin of target=expand); "
                         "aux = DECOUPLED addition: same facts as standalone 1-hop QA rows "
                         "appended to the subset (KG-SFT/GraphGen-style knowledge addition); "
                         "kgexpl = KG-SFT-like path explanation field; "
                         "boundary = answer-set hard-negative field")
    ap.add_argument("--max-sentences", type=int, default=8, help="context mode")
    ap.add_argument("--cap", type=int, default=8, help="clarify: max answers given a clause")
    ap.add_argument("--negative-cap", type=int, default=8,
                    help="boundary: max same-type hard negatives per question")
    ap.add_argument("--corrupt-facts", action="store_true",
                    help="clarify content-control: swap fact endpoints for plausible-but-false ones")
    ap.add_argument("--split-cap", type=int, default=4,
                    help="split: max rows per question (match expand's --expand-k)")
    ap.add_argument("--shuffle-conditions", action="store_true",
                    help="split mismatch-control: rotate conditions across a question's answers")
    ap.add_argument("--lessons-cap", type=int, default=6,
                    help="lessons: max atomic lessons per multi-hop question")
    ap.add_argument("--lessons-source", choices=["subset", "pool"], default="subset",
                    help="lessons: mine from the subset's own questions (default) or the "
                         "WHOLE aligned pool (coverage-scaling test, writes *_lessonsfull)")
    ap.add_argument("--disc-per-q", type=int, default=2, help="disc: selection rows per question")
    ap.add_argument("--disc-min-nans", type=int, default=1, help="disc: only augment questions with >= this many gold")
    ap.add_argument("--disc-gold", type=int, default=2, help="disc: gold members placed among the options")
    ap.add_argument("--disc-distractors", type=int, default=4, help="disc: same-type distractors per options list")
    ap.add_argument("--disc-random-negs", action="store_true",
                    help="disc content-control: distractors sampled at random from the template "
                         "(writes *_discrand) instead of the popular fallback shortlist")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    config.ensure_dirs()
    if args.mode == "disc":
        run_disc(args)
        return
    if args.mode == "kgexpl":
        run_kgexpl(args)
        return
    if args.mode == "boundary":
        run_boundary(args)
        return
    if args.mode == "clarify":
        run_clarify(args)
        return
    if args.mode == "split":
        run_split(args)
        return
    if args.mode == "aux":
        run_aux(args)
        return
    if args.mode == "lessons":
        run_lessons(args)
        return

    # ---- legacy context mode (unchanged behavior) ----
    paths_by_qid = {q: (a.get("sample_paths") or [])
                    for q, a in _load_aligned(("sample_paths",)).items()}

    src = config.SELECTION_DIR / f"{args.policy}.jsonl"
    out = config.SELECTION_DIR / f"{args.policy}_aug.jsonl"
    n, n_with_ctx = 0, 0
    with open(src, encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
        for line in fin:
            r = json.loads(line)
            narr = build_narrative(paths_by_qid.get(r["qid"], []), args.max_sentences)
            if narr:
                n_with_ctx += 1
                r["question"] = f"Context: {narr}\nQuestion: {r['question']}"
            n += 1
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[augment] wrote {out} ({n} examples, {n_with_ctx} with KG context)",
          file=sys.stderr)
    # show a couple of examples
    print("\n=== sample augmented inputs ===")
    for line in open(out, encoding="utf-8").readlines()[:3]:
        r = json.loads(line)
        print("-", r["question"].replace("\n", " ")[:240], "=>", r["answers"][:3])


if __name__ == "__main__":
    main()
