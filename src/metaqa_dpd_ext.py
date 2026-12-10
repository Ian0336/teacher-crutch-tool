"""MetaQA DPD extension subset builder.

Builds the MetaQA counterparts of the WebQSP DPD-v2 arms that looked most
useful: relevance-gated one-hop lessons and topic-starting two-hop path lessons.

Examples:
  python src/metaqa_dpd_ext.py one-hop-gated --policy random \
      --tag lessons_gaterel --lesson-bank random_lessons \
      --gate high-card-or-low-pop --min-source-answers 4 --max-answer-frequency 2

  python src/metaqa_dpd_ext.py path2 --policy random \
      --tag path2_ti2 --topic-only --lessons-cap 2
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

import config


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_aligned() -> dict[str, dict]:
    with open(config.ALIGN_DIR / "aligned_train.jsonl", encoding="utf-8") as f:
        return {r["qid"]: r for r in (json.loads(line) for line in f if line.strip())}


def answer_frequency(aligned: dict[str, dict]) -> Counter:
    c = Counter()
    for r in aligned.values():
        for a in r.get("answers", []):
            c[str(a).lower()] += 1
    return c


def keep_source(r: dict, gate: str, min_source_answers: int, max_answer_frequency: int,
                ans_freq: Counter) -> bool:
    answers = r.get("answers", [])
    freqs = [ans_freq[str(a).lower()] for a in answers]
    high_card = len(answers) >= min_source_answers
    low_pop = (min(freqs) if freqs else 10**12) <= max_answer_frequency
    if gate == "none":
        return True
    if gate == "high-card":
        return high_card
    if gate == "low-pop":
        return low_pop
    if gate == "high-card-or-low-pop":
        return high_card or low_pop
    if gate == "high-card-and-low-pop":
        return high_card and low_pop
    raise AssertionError(gate)


def source_records(base_rows: list[dict], aligned: dict[str, dict], source: str) -> list[dict]:
    if source == "subset":
        return base_rows
    return list(aligned.values())


def path_rel(tr: list) -> tuple[str, bool]:
    return str(tr[1]), bool(tr[2])


def rel_phrase(kind: str, rev: bool) -> str:
    text = kind.replace("_", " ")
    return f"inverse {text}" if rev else text


def path2_question(head: str, tr1: list, tr2: list) -> str:
    r1, rev1 = path_rel(tr1)
    r2, rev2 = path_rel(tr2)
    return (f"starting from {head}, follow {rel_phrase(r1, rev1)}, "
            f"then {rel_phrase(r2, rev2)}. what entities are reached")


def twohop_answers(g, head: str, tr1: list, tr2: list, ans_cap: int, q_lower: str) -> list[str]:
    r1, rev1 = path_rel(tr1)
    r2, rev2 = path_rel(tr2)
    tails = set()
    for _, mid, a1 in g.out_edges(head, data=True):
        if a1.get("kind") != r1 or bool(a1.get("rev", False)) != rev1:
            continue
        for _, tail, a2 in g.out_edges(mid, data=True):
            if a2.get("kind") == r2 and bool(a2.get("rev", False)) == rev2:
                tails.add(str(tail))
    return [a for a in sorted(tails) if a.lower() not in q_lower][:ans_cap]


def write_rows(path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def source_qid(qid: str) -> str:
    return qid.split("#les", 1)[0]


def run_onehop_gated(args) -> None:
    config.ensure_dirs()
    aligned = load_aligned()
    ans_freq = answer_frequency(aligned)
    base_path = config.SELECTION_DIR / f"{args.policy}.jsonl"
    base_rows = load_jsonl(base_path)
    bank_path = config.SELECTION_DIR / f"{args.lesson_bank}.jsonl"
    bank_rows = load_jsonl(bank_path)
    bank_lessons = [r for r in bank_rows if "#les" in str(r.get("qid", ""))]

    eligible = {qid for qid, r in aligned.items()
                if int(r.get("hop", 0)) >= 2
                and keep_source(r, args.gate, args.min_source_answers,
                                args.max_answer_frequency, ans_freq)}
    lessons = []
    rel_hist = Counter()
    src_seen = set()
    for r in bank_lessons:
        sqid = source_qid(str(r.get("qid", "")))
        if sqid not in eligible:
            continue
        r = dict(r)
        r["source_gate"] = args.gate
        lessons.append(r)
        rel_hist[r.get("rel", "?")] += 1
        src_seen.add(sqid)

    out = config.SELECTION_DIR / f"{args.policy}_{args.tag}.jsonl"
    write_rows(out, base_rows + lessons)
    n_ans = [len(r["answers"]) for r in lessons]
    print(f"[metaqa-dpd] wrote {out} ({len(base_rows)} base + {len(lessons)} lessons)",
          file=sys.stderr)
    print(f"[metaqa-dpd] lesson_bank={args.lesson_bank} gate={args.gate} "
          f"eligible_sources={len(eligible)} with_lessons={len(src_seen)}")
    print(f"[metaqa-dpd] answers/lesson mean {sum(n_ans)/max(1, len(n_ans)):.2f} | "
          f"relations {dict(rel_hist.most_common())}")
    print("=== samples ===")
    for r in lessons[:5]:
        print(f"- {r['question']} -> {r['answers'][:3]}{'...' if len(r['answers']) > 3 else ''}")


def run_path2(args) -> None:
    config.ensure_dirs()
    aligned = load_aligned()
    base_path = config.SELECTION_DIR / f"{args.policy}.jsonl"
    base_rows = load_jsonl(base_path)
    fact_tails: dict[tuple, set[str]] = {}
    for a in aligned.values():
        for path in a.get("sample_paths") or []:
            for i in range(len(path) - 1):
                tr1, tr2 = path[i], path[i + 1]
                r1, rev1 = path_rel(tr1)
                r2, rev2 = path_rel(tr2)
                key = (str(tr1[0]), r1, rev1, r2, rev2)
                fact_tails.setdefault(key, set()).add(str(tr2[3]))

    lessons, seen = [], set()
    rel_hist = Counter()
    src_with_lesson = 0
    for r in source_records(base_rows, aligned, args.source):
        a = aligned.get(r["qid"]) or {}
        topic_nodes = set(a.get("topic_nodes") or [])
        paths = a.get("sample_paths") or []
        cands = []
        for path in paths:
            for i in range(len(path) - 1):
                tr1, tr2 = path[i], path[i + 1]
                if args.topic_only and tr1[0] not in topic_nodes:
                    continue
                cands.append((tr1, tr2, tr1[0] in topic_nodes))
        cands.sort(key=lambda x: (not x[2], x[0][1], x[1][1], str(x[0][0])))

        added = 0
        for tr1, tr2, _ in cands:
            if added >= args.lessons_cap:
                break
            q = path2_question(str(tr1[0]), tr1, tr2)
            ql = q.lower()
            if ql in seen:
                continue
            r1, rev1 = path_rel(tr1)
            r2, rev2 = path_rel(tr2)
            answers = [a for a in sorted(fact_tails.get((str(tr1[0]), r1, rev1, r2, rev2), set()))
                       if a.lower() not in ql][:args.ans_cap]
            if not answers:
                continue
            seen.add(ql)
            rel_key = f"{r1}{'^-1' if rev1 else ''}/{r2}{'^-1' if rev2 else ''}"
            lessons.append({"qid": f"{r['qid']}#lesp2{len(lessons)}",
                            "hop": 2, "rel": rel_key, "path_hops": 2,
                            "question": q, "answers": answers})
            rel_hist[rel_key] += 1
            added += 1
        src_with_lesson += bool(added)

    out = config.SELECTION_DIR / f"{args.policy}_{args.tag}.jsonl"
    write_rows(out, base_rows + lessons)
    n_ans = [len(r["answers"]) for r in lessons]
    print(f"[metaqa-dpd] wrote {out} ({len(base_rows)} base + {len(lessons)} path2 lessons)",
          file=sys.stderr)
    print(f"[metaqa-dpd] source={args.source} topic_only={args.topic_only} "
          f"with_lessons={src_with_lesson}")
    print(f"[metaqa-dpd] answers/lesson mean {sum(n_ans)/max(1, len(n_ans)):.2f} | "
          f"top paths {dict(rel_hist.most_common(10))}")
    print("=== samples ===")
    for r in lessons[:5]:
        print(f"- {r['question']} -> {r['answers'][:3]}{'...' if len(r['answers']) > 3 else ''}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)

    p1 = sub.add_parser("one-hop-gated")
    p1.add_argument("--policy", default="random")
    p1.add_argument("--tag", required=True)
    p1.add_argument("--lesson-bank", default="random_lessonsfull",
                    help="existing lesson-bank subset to filter, e.g. random_lessonsfull")
    p1.add_argument("--gate",
                    choices=["none", "high-card", "low-pop",
                             "high-card-or-low-pop", "high-card-and-low-pop"],
                    default="high-card-or-low-pop")
    p1.add_argument("--min-source-answers", type=int, default=4)
    p1.add_argument("--max-answer-frequency", type=int, default=2)

    p2 = sub.add_parser("path2")
    p2.add_argument("--policy", default="random")
    p2.add_argument("--tag", required=True)
    p2.add_argument("--source", choices=["subset", "pool"], default="subset")
    p2.add_argument("--lessons-cap", type=int, default=6)
    p2.add_argument("--ans-cap", type=int, default=8)
    p2.add_argument("--topic-only", action="store_true")

    args = ap.parse_args()
    if args.mode == "one-hop-gated":
        run_onehop_gated(args)
    elif args.mode == "path2":
        run_path2(args)
    else:
        raise AssertionError(args.mode)


if __name__ == "__main__":
    main()
