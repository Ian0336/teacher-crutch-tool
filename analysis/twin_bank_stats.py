"""How the corrupted twins differ from the faithful coupled arms, from the saved training banks
(appendix S4.1). Offline; uses the tokenizer file saved with a Qwen3-8B run for token counts.

  split / splitbad      results/selection_runs/random_split{,bad}.jsonl      (row-aligned)
  clarify / clarifybad  results/selection_runs/random_clarify{,bad}.jsonl    (row-aligned)

  python analysis/twin_bank_stats.py
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from common import ROOT, RUNS, dump

SEL = ROOT / "results/selection_runs"
load = lambda name: [json.loads(l) for l in open(SEL / name, encoding="utf-8") if l.strip()]
words = lambda s: len(s.split())


def tokens_fn():
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(RUNS / "Qwen3-8B__random_split_seed0" / "tokenizer.json"))
        tok.no_truncation()   # the saved file carries the truncation/padding settings of its run
        tok.no_padding()
        return lambda s: len(tok.encode(s, add_special_tokens=False).ids)
    except Exception as e:  # tokenizer not available offline
        print("[tokenizer] not available:", e)
        return None


def clarify_target(r) -> str:
    """the training target as sft_train.py builds it for --target clarify"""
    ans = " | ".join(r["answers"][:8]) if isinstance(r["answers"], list) else str(r["answers"])
    c = (r.get("clarify") or "").strip()
    return f"{c} => {ans}" if c else ans


def main() -> None:
    ntok = tokens_fn()
    out = {}
    base = {r["qid"]: r for r in load("random.jsonl")}

    # ---- split vs splitbad -----------------------------------------------------------------
    S, SB = load("random_split.jsonl"), load("random_splitbad.jsonl")
    assert [r["qid"] for r in S] == [r["qid"] for r in SB] and [r["answers"] for r in S] == [r["answers"] for r in SB]
    rows_per_q = Counter(r["qid"].split("#")[0] for r in S)
    same = [a for a, b in zip(S, SB) if a["question"] == b["question"]]
    bare = lambda r: r["question"] == base[r["qid"].split("#")[0]]["question"]
    d = {"rows": len(S), "source_questions": len(rows_per_q),
         "questions_with_one_row": int(sum(v == 1 for v in rows_per_q.values())),
         "rows_identical_in_twin": len(same),
         "identical_rows_from_one_row_questions": int(sum(rows_per_q[a["qid"].split("#")[0]] == 1 for a in same)),
         "identical_rows_from_multi_row_questions": int(sum(rows_per_q[a["qid"].split("#")[0]] > 1 for a in same)),
         "rows_without_condition_split": int(sum(bare(r) for r in S)), "rows_without_condition_splitbad": int(sum(bare(r) for r in SB)),
         "mean_prompt_words_split": float(np.mean([words(r["question"]) for r in S])),
         "mean_prompt_words_splitbad": float(np.mean([words(r["question"]) for r in SB]))}
    d["share_rows_identical"] = d["rows_identical_in_twin"] / d["rows"]
    if ntok:
        ts, tb = [ntok(r["question"]) for r in S], [ntok(r["question"]) for r in SB]
        d |= {"mean_prompt_tokens_split": float(np.mean(ts)), "mean_prompt_tokens_splitbad": float(np.mean(tb)),
              "rows_with_different_token_count": int(sum(a != b for a, b in zip(ts, tb))),
              "mean_abs_token_difference": float(np.mean([abs(a - b) for a, b in zip(ts, tb)])),
              "max_prompt_tokens": int(max(max(ts), max(tb)))}
    out["split"] = d
    print("[split]", d)

    # ---- clarify vs clarifybad ------------------------------------------------------------
    C, CB = load("random_clarify.jsonl"), load("random_clarifybad.jsonl")
    assert [r["qid"] for r in C] == [r["qid"] for r in CB] and [r["answers"] for r in C] == [r["answers"] for r in CB]
    for r in C + CB:
        if isinstance(r["answers"], str):   # stored as a printed list in some banks
            import ast
            r["answers"] = ast.literal_eval(r["answers"])
    cl = lambda r: (r.get("clarify") or "").strip()
    d = {"rows": len(C),
         "rows_without_clause_clarify": int(sum(not cl(r) for r in C)), "rows_without_clause_clarifybad": int(sum(not cl(r) for r in CB)),
         "targets_identical_in_twin": int(sum(clarify_target(a) == clarify_target(b) for a, b in zip(C, CB))),
         "identical_targets_without_clause": int(sum(clarify_target(a) == clarify_target(b) and not cl(a) for a, b in zip(C, CB))),
         "mean_clause_words_clarify": float(np.mean([words(cl(r)) for r in C])),
         "mean_clause_words_clarifybad": float(np.mean([words(cl(r)) for r in CB])),
         "rows_with_same_clause_word_count": int(sum(words(cl(a)) == words(cl(b)) for a, b in zip(C, CB)))}
    if ntok:
        ta, tb = [ntok(clarify_target(r)) for r in C], [ntok(clarify_target(r)) for r in CB]
        d |= {"mean_target_tokens_clarify": float(np.mean(ta)), "mean_target_tokens_clarifybad": float(np.mean(tb)),
              "targets_with_different_token_count": int(sum(a != b for a, b in zip(ta, tb))),
              "mean_abs_token_difference": float(np.mean([abs(a - b) for a, b in zip(ta, tb)])),
              "median_abs_token_difference": float(np.median([abs(a - b) for a, b in zip(ta, tb)])),
              "targets_over_192_tokens_clarify": int(sum(a > 192 for a in ta)), "targets_over_192_tokens_clarifybad": int(sum(b > 192 for b in tb)),
              "max_target_tokens": int(max(max(ta), max(tb)))}
    out["clarify"] = d
    print("[clarify]", d)
    dump("twin_bank_stats", out)


if __name__ == "__main__":
    main()
