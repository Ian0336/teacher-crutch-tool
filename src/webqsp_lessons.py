"""DPD lessons for WebQSP — decompose train-pool subgraphs into atomic fact QA.

Mirrors the MetaQA `lessonsfull` winner: mine from the WHOLE train pool's
question subgraphs (2-hop topic neighborhoods = question-relevant region).
Two fact sources:
  * direct edges (h, r, t) with BOTH endpoints named (mid2name.tsv);
  * CVT-collapsed paths h -r1-> cvt -r2-> t where cvt is unnamed (Freebase
    n-ary mediators carry no names by design) and h, t are named.
Valid answer sets are aggregated GLOBALLY across all train subgraphs for each
(head, relation) key, so probing doesn't mistake another-valid-answer for a
knowledge gap (subgraph-local sets would be incomplete; noted limitation).
Per-question priority: topic-incident facts first (most question-relevant),
then the rest; cap --lessons-cap per question; global dedupe by question text;
answers never leak into the lesson question.

  python src/webqsp_lessons.py                       # writes random_lessons.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict

import config
from webqsp_load import ncard_bucket


# schema/meta relations carry no world knowledge — exclude from lessons
_REL_BLACKLIST = ("freebase.", "common.", "type.", "user.", "kg.", "dataworld.",
                  "base.descriptive_names.", "base.schemastaging.")


def _junk(rel: str) -> bool:
    return any(part.startswith(_REL_BLACKLIST) for part in rel.split("/"))


def seg(rel: str) -> str:
    return rel.split(".")[-1].replace("_", " ").strip()


def lesson_question(head_name: str, rel: str) -> str:
    return f"what is the {seg(rel)} of {head_name}"


def answer_texts(r: dict) -> list[str]:
    seen, out = set(), []
    for a in r.get("answers", []):
        text = a.get("text") if isinstance(a, dict) else str(a)
        text = (text or "").strip()
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="random", help="subset to append lessons to")
    ap.add_argument("--lessons-cap", type=int, default=8, help="max lessons per question")
    ap.add_argument("--ans-cap", type=int, default=8)
    ap.add_argument("--topic-only", action="store_true",
                    help="mixture control (#8): keep only topic-incident lessons")
    ap.add_argument("--gate",
                    choices=["none", "high-card", "low-pop",
                             "high-card-or-low-pop", "high-card-and-low-pop"],
                    default="none",
                    help="source-question gate for relevance-targeted lessons")
    ap.add_argument("--min-source-answers", type=int, default=4,
                    help="high-card gate threshold on source question answer count")
    ap.add_argument("--max-answer-frequency", type=int, default=2,
                    help="low-pop gate threshold: source has an answer appearing in <= this many train questions")
    ap.add_argument("--tag", default="lessons", help="output suffix: <policy>_<tag>.jsonl")
    ap.add_argument("--mid2name", default="mid2name.tsv",
                    help="name-map tsv under WEBQSP_DATA_DIR (mid2name_trainonly.tsv = train-only leakage ablation)")
    args = ap.parse_args()
    config.webqsp_ensure_dirs()

    mid2name = {}
    with open(config.WEBQSP_DATA_DIR / args.mid2name, encoding="utf-8") as f:
        for line in f:
            mid, _, name = line.rstrip("\n").partition("\t")
            if name:
                mid2name[mid] = name
    ents = [l.strip() for l in open(config.WEBQSP_DATA_DIR / "entities.txt", encoding="utf-8")]
    rels = [l.strip() for l in open(config.WEBQSP_DATA_DIR / "relations.txt", encoding="utf-8")]
    gname = [mid2name.get(m) for m in ents]          # global idx -> name | None
    print(f"[wq-lessons] {len(mid2name)} named mids", file=sys.stderr)

    src = config.WEBQSP_DATA_DIR / "train_simple.json"
    ans_freq = Counter()
    with open(src, encoding="utf-8") as f:
        for line in f:
            for text in answer_texts(json.loads(line)):
                ans_freq[text.lower()] += 1

    def keep_source(meta: dict) -> bool:
        high_card = meta["n_answers"] >= args.min_source_answers
        low_pop = meta["min_answer_freq"] <= args.max_answer_frequency
        if args.gate == "none":
            return True
        if args.gate == "high-card":
            return high_card
        if args.gate == "low-pop":
            return low_pop
        if args.gate == "high-card-or-low-pop":
            return high_card or low_pop
        if args.gate == "high-card-and-low-pop":
            return high_card and low_pop
        raise AssertionError(args.gate)

    # ---- pass 1: global (head, rel) -> tail-name set + per-question candidates
    facts = defaultdict(set)                          # (h_gid, rel_str) -> {t_gid}
    perq: list[tuple[str, list, dict]] = []           # (qid, candidates, source metadata)
    with open(src, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            texts = answer_texts(r)
            freqs = [ans_freq[t.lower()] for t in texts]
            meta = {"n_answers": len(texts),
                    "min_answer_freq": min(freqs) if freqs else 10**12}
            tuples = r["subgraph"]["tuples"]          # h/t are GLOBAL entity ids
            topic_g = set(r["entities"])

            def nm(g):
                return gname[g] if g < len(gname) else None

            out_by = defaultdict(list)
            cands = []
            for h, rr, t in tuples:
                out_by[h].append((rr, t))
            for h, rr, t in tuples:
                if _junk(rels[rr]):
                    continue
                if nm(h) and nm(t):
                    facts[(h, rels[rr])].add(t)
                    cands.append((h, rels[rr], h in topic_g))
                elif nm(h) and not nm(t):             # h -r1-> cvt -r2-> t2
                    for r2, t2 in out_by[t]:
                        if nm(t2) and not _junk(rels[r2]):
                            comp = f"{rels[rr]}/{rels[r2]}"
                            facts[(h, comp)].add(t2)
                            cands.append((h, comp, h in topic_g))
            perq.append((r["id"], cands, meta))
    print(f"[wq-lessons] global fact keys: {len(facts)}", file=sys.stderr)

    # ---- pass 2: build lessons (topic-incident first, dedupe, leak filter)
    lessons, seen = [], set()
    rel_hist = Counter()
    n_cvt = 0
    kept_sources = 0
    for qid, cands, meta in perq:
        if not keep_source(meta):
            continue
        kept_sources += 1
        if args.topic_only:
            cands = [c for c in cands if c[2]]
        cands.sort(key=lambda c: (not c[2], c[1]))    # topic-incident first, stable
        added = 0
        for hg, rel, _ in cands:
            if added >= args.lessons_cap:
                break
            q = lesson_question(gname[hg], rel)
            ql = q.lower()
            if ql in seen:
                continue
            answers = sorted(gname[t] for t in facts[(hg, rel)] if gname[t])
            answers = [a for a in answers if a.lower() not in ql][:args.ans_cap]
            if not answers:
                continue
            seen.add(ql)
            lesson = {"qid": f"{qid}#les{len(lessons)}",
                      "hop": ncard_bucket(len(answers)),
                      "rel": rel, "question": q, "answers": answers}
            if args.gate != "none":
                lesson.update({"source_gate": args.gate,
                               "source_n_answers": meta["n_answers"],
                               "source_min_answer_freq": meta["min_answer_freq"]})
            lessons.append(lesson)
            rel_hist[seg(rel)] += 1
            n_cvt += "/" in rel
            added += 1

    subset_path = config.WEBQSP_SELECTION_DIR / f"{args.policy}.jsonl"
    rows = [json.loads(l) for l in open(subset_path, encoding="utf-8") if l.strip()]
    out = config.WEBQSP_SELECTION_DIR / f"{args.policy}_{args.tag}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows + lessons:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_ans = [len(r["answers"]) for r in lessons]
    if args.gate != "none":
        print(f"[wq-lessons] gate={args.gate}: kept {kept_sources}/{len(perq)} train sources "
              f"(min_source_answers={args.min_source_answers}, "
              f"max_answer_frequency={args.max_answer_frequency})", file=sys.stderr)
    print(f"[wq-lessons] wrote {out} ({len(rows)} original + {len(lessons)} lessons; "
          f"{n_cvt} CVT-collapsed)", file=sys.stderr)
    print(f"[wq-lessons] answers/lesson mean {sum(n_ans)/max(1,len(n_ans)):.2f} | "
          f"top relations: {dict(rel_hist.most_common(10))}")
    print("=== samples ===")
    for r in lessons[:5]:
        print(f"- {r['question']}  ->  {r['answers'][:3]}{'...' if len(r['answers'])>3 else ''}")


if __name__ == "__main__":
    main()
