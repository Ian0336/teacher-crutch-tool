"""Between-seed variability including the post-acceptance seeds (reported in the appendix only).

Extends src/seed_var.py without changing it. The contrast list is read from seed_var.CONTRASTS;
each contrast's (arm, baseline) directory pattern is derived from its seed-0 pair, and every seed
for which BOTH directories hold an eval_detail.json is used. The seeds listed in seed_var.py are
the ones behind the submitted paper and the post-submission experiments; any further seed was trained after
acceptance and is marked with '+'.

Post-acceptance runs are kept OUT of the original result roots, because compare.py, stats.py and
twin_report.py pool every seed directory they find and would silently change the submitted
numbers. They live in
    results/post_acceptance/runs/                 (generative arms, verifier adapters)
    results/executor_runs/post_acceptance/        (MetaQA verifier cells)
    results/webqsp_executor_runs/post_acceptance/ (WebQSP verifier cells)
and are looked up there after the original location.

  PYTHONPATH=src python src/seed_var_extra.py [out.json] [--only SUBSTR] [--n-boot 10000]

Per contrast it prints the per-seed point estimates (arm seed s minus baseline seed s, same eval
set), then mean, SD (ddof=1) and the seed-level t interval (seeds as the unit, df = n-1) twice:
for the submitted seeds only (must equal seed_var.py) and for all available seeds. It also gives
the question-level paired bootstrap used in the paper (per-question scores averaged over seeds,
questions resampled) for both seed sets; that interval is conditional on the trained seeds.
Nothing is retrained or re-evaluated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import seed_var as sv

ROOT = sv.ROOT
POST_RUNS = ROOT / "results/post_acceptance/runs"
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
MAX_SEED = 10


def _pattern(d0: Path) -> tuple[Path, str, str]:
    """Split a seed-0 directory into (parent, name-before-seed, name-after-seed)."""
    before, sep, after = d0.name.rpartition("_seed0")
    if not sep:
        raise ValueError(f"no _seed0 in {d0}")
    return d0.parent, before, after


def _locate(parent: Path, before: str, after: str, s: int) -> tuple[Path | None, bool]:
    """Return (directory holding eval_detail.json, is_post_acceptance_location)."""
    name = f"{before}_seed{s}{after}"
    orig = parent / name
    if (orig / "eval_detail.json").exists():
        return orig, False
    alt = (POST_RUNS / name) if parent == sv.R else (parent / "post_acceptance" / name)
    if (alt / "eval_detail.json").exists():
        return alt, True
    return None, False


def _per_question(d: Path, metric: str) -> dict[str, float]:
    return {r["qid"]: float(r[metric]) for r in json.loads((d / "eval_detail.json").read_text())}


def _seed_stats(ds: np.ndarray) -> dict:
    n = len(ds)
    m = float(ds.mean())
    out = {"n_seeds": n, "mean": round(m, 4)}
    if n >= 2:
        sd = float(ds.std(ddof=1))
        hw = T975[n - 1] * sd / np.sqrt(n)
        out.update({"sd": round(sd, 4), "range": round(float(ds.max() - ds.min()), 4),
                    "t_ci95": [round(m - hw, 4), round(m + hw, 4)],
                    "t_excludes_zero": bool((m - hw) * (m + hw) > 0),
                    "same_sign_all_seeds": bool(np.all(np.sign(ds) == np.sign(m)))})
    return out


def _question_boot(arm: list[dict], base: list[dict], n_boot: int) -> dict:
    """Paper-style CI: average each question over seeds, pair by qid, resample questions."""
    qids = sorted(set.intersection(*[set(x) for x in arm + base]))
    a = np.mean([[x[q] for q in qids] for x in arm], axis=0)
    b = np.mean([[x[q] for q in qids] for x in base], axis=0)
    d = a - b
    rng = np.random.default_rng(0)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"delta": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "excludes_zero": bool(lo > 0 or hi < 0), "n_questions": len(qids)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=None, help="write the JSON summary here")
    ap.add_argument("--only", default=None, help="substring filter on contrast labels")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    rows = []
    for label, metric, pairs, grp in sv.CONTRASTS:
        if args.only and args.only.lower() not in label.lower():
            continue
        n_sub = len(pairs)                                   # seeds behind the submitted numbers
        ap_, ab_, aa_ = _pattern(pairs[0][0])
        bp_, bb_, ba_ = _pattern(pairs[0][1])
        seeds, deltas, arm_abs, base_abs, post, arm_q, base_q = [], [], [], [], [], [], []
        for s in range(MAX_SEED):
            a, a_post = _locate(ap_, ab_, aa_, s)
            b, b_post = _locate(bp_, bb_, ba_, s)
            if a is None or b is None:
                if s < n_sub:
                    raise SystemExit(f"MISSING submitted seed {s} for {label}")
                continue
            qa, qb = _per_question(a, metric), _per_question(b, metric)
            if set(qa) != set(qb):
                raise SystemExit(f"eval sets differ for {label} seed {s}: {len(qa)} vs {len(qb)}")
            if s < n_sub and (a_post or b_post):
                raise SystemExit(f"submitted seed {s} of {label} found only in post_acceptance")
            seeds.append(s)
            arm_q.append(qa)
            base_q.append(qb)
            arm_abs.append(float(np.mean(list(qa.values()))))
            base_abs.append(float(np.mean(list(qb.values()))))
            deltas.append(arm_abs[-1] - base_abs[-1])
            post.append(s >= n_sub)
        ds = np.array(deltas)
        row = {"label": label, "metric": metric, "group": grp, "seeds": seeds,
               "post_acceptance": post, "n_questions": len(arm_q[0]),
               "per_seed_delta": [round(x, 4) for x in deltas],
               "per_seed_arm": [round(x, 4) for x in arm_abs],
               "per_seed_base": [round(x, 4) for x in base_abs],
               "submitted": _seed_stats(ds[:n_sub]),
               "submitted_question_boot": _question_boot(arm_q[:n_sub], base_q[:n_sub], args.n_boot)}
        if len(seeds) > n_sub:
            row["all"] = _seed_stats(ds)
            row["all_question_boot"] = _question_boot(arm_q, base_q, args.n_boot)
            row["post_only"] = _seed_stats(ds[n_sub:])
        rows.append(row)

        def fmt(st: dict) -> str:
            if "sd" not in st:
                return f"n={st['n_seeds']} mean {st['mean']:+.4f}"
            lo, hi = st["t_ci95"]
            return (f"n={st['n_seeds']} mean {st['mean']:+.4f} SD {st['sd']:.4f} "
                    f"t-CI [{lo:+.4f},{hi:+.4f}]{'*' if st['t_excludes_zero'] else ' '} "
                    f"{'same sign' if st['same_sign_all_seeds'] else 'MIXED sign'}")

        def fmtb(bt: dict) -> str:
            lo, hi = bt["ci95"]
            return f"question-level {bt['delta']:+.4f} [{lo:+.4f},{hi:+.4f}]{'*' if bt['excludes_zero'] else ' '}"

        per = "  ".join(f"s{s}{'+' if p else ''} {d:+.4f}" for s, p, d in zip(seeds, post, deltas))
        print(f"\n{label}  [{metric}, n={row['n_questions']} questions]")
        print(f"  per seed (arm - base): {per}")
        print("  arm abs : " + "  ".join(f"{x:.4f}" for x in arm_abs))
        print("  base abs: " + "  ".join(f"{x:.4f}" for x in base_abs))
        print(f"  submitted seeds : {fmt(row['submitted'])} | {fmtb(row['submitted_question_boot'])}")
        if "all" in row:
            print(f"  all seeds (+post): {fmt(row['all'])} | {fmtb(row['all_question_boot'])}")
    n_ext = sum("all" in r for r in rows)
    print(f"\n{len(rows)} contrasts; {n_ext} with post-acceptance seeds ('+'). '*' = interval excludes 0.")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
