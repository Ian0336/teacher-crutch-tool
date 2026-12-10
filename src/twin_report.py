"""Grounding-twin 2x2 report (train x test evidence factorial).

Works for BOTH testbeds (auto-discovers cells by run-dir name):
  MetaQA : python src/twin_report.py --runs-dir results/executor_runs
  WebQSP : python src/twin_report.py --runs-dir results/webqsp_executor_runs

Cells (train-evidence / test-evidence):
  A = path/path  (grounded)         B = path/none  (crutch collapse)
  C = none/none  (closed-book floor) D = none/path  (evidence-naive)

Predicted ordering: B < C < A (seed-consistent); inversion A-C; A-C grows with
answer-set cardinality (n_answers). Overall F1 uses each cell's F1-optimal
threshold from threshold_sweep.json (calibration-fair); per-bucket and
recall-covered cuts use the default-threshold eval_detail.json.
"""
from __future__ import annotations
import argparse, json, glob, os, re, statistics, collections

CELL_OF = {("EV", "EV"): "A", ("EV", "NOEV"): "B",
           ("NOEV", "NOEV"): "C", ("NOEV", "EV"): "D"}
DESC = {"A": "train=path / test=path  (grounded)",
        "B": "train=path / test=none  (crutch collapse)",
        "C": "train=none / test=none  (closed-book floor)",
        "D": "train=none / test=path  (evidence-naive)"}
PAT = re.compile(r"train(EV|NOEV)_test(EV|NOEV)_seed(\d+)")


def discover(runs_dir: str) -> dict[str, dict[int, str]]:
    out: dict[str, dict[int, str]] = collections.defaultdict(dict)
    for d in sorted(glob.glob(os.path.join(runs_dir, "*train*test*seed*"))):
        m = PAT.search(os.path.basename(d))
        if not m:
            continue
        cell = CELL_OF.get((m.group(1), m.group(2)))
        if cell and os.path.exists(os.path.join(d, "eval.json")):
            out[cell][int(m.group(3))] = d
    return out


def load(d: str):
    ej = json.load(open(os.path.join(d, "eval.json")))
    swp = os.path.join(d, "threshold_sweep.json")
    sw = json.load(open(swp)) if os.path.exists(swp) else None
    dp = os.path.join(d, "eval_detail.json")
    det = json.load(open(dp)) if os.path.exists(dp) else None
    return ej, sw, det


def f1opt(sw):
    if not sw:
        return None
    b = max(sw, key=lambda x: x["metrics"]["overall"]["f1"])
    return b["threshold"], b["metrics"]["overall"]


def bkey(n: int) -> str:
    return "n=1" if n == 1 else "n=2-3" if n <= 3 else "n=4-8" if n <= 8 else "n=9+"


BUCKETS = ["n=1", "n=2-3", "n=4-8", "n=9+"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="results/executor_runs")
    ap.add_argument("--out", default=None, help="markdown out (default <runs-dir>/twin_report.md)")
    args = ap.parse_args()

    cells = discover(args.runs_dir)
    if not cells:
        print(f"[twin] no cells found under {args.runs_dir} (need *trainEV_testEV_seed*/ etc.)")
        return

    # data[cell][seed] = (ej, sw, det)
    data = {c: {s: load(d) for s, d in sd.items()} for c, sd in cells.items()}
    md = [f"# Grounding-twin 2x2 — {args.runs_dir}\n"]

    def cell_overall(cell, opt):
        vals = []
        for s, (ej, sw, det) in sorted(data.get(cell, {}).items()):
            fo = f1opt(sw)
            vals.append((fo[1] if (opt and fo) else ej["metrics"]["overall"])["f1"])
        return (statistics.mean(vals), len(vals)) if vals else (float("nan"), 0)

    # --- per cell / seed ---
    print("CELL  seed  F1(def)  P      R      | F1(opt)@thr   hit1")
    print("-" * 70)
    md += ["| cell | seed | F1 def | P | R | F1 opt@thr | hit1 |",
           "|---|---|---|---|---|---|---|"]
    for cell in "ABCD":
        for s, (ej, sw, det) in sorted(data.get(cell, {}).items()):
            ov = ej["metrics"]["overall"]
            fo = f1opt(sw)
            fos = f"{fo[1]['f1']:.3f}@{fo[0]:+g}" if fo else "n/a"
            print(f"{cell}     {s}    {ov['f1']:.3f}   {ov['prec']:.3f}  {ov['rec']:.3f}  |  {fos}   {ov['hit1']:.3f}")
            md.append(f"| {cell} | {s} | {ov['f1']:.3f} | {ov['prec']:.3f} | {ov['rec']:.3f} | {fos} | {ov['hit1']:.3f} |")

    # --- seed-averaged 2x2 + three-point ordering ---
    print("\n=== seed-averaged overall F1 (default / F1-opt) ===")
    md += ["\n## Seed-averaged overall F1\n", "| cell | desc | F1 def | F1 opt | n_seeds |", "|---|---|---|---|---|"]
    for cell in "ABCD":
        if cell not in data:
            print(f"{cell}: MISSING"); md.append(f"| {cell} | {DESC[cell]} | MISSING | | |"); continue
        d_def, n = cell_overall(cell, False)
        d_opt, _ = cell_overall(cell, True)
        print(f"{cell} {DESC[cell]:38s} F1 def {d_def:.3f} | opt {d_opt:.3f} (n_seeds={n})")
        md.append(f"| {cell} | {DESC[cell]} | {d_def:.3f} | {d_opt:.3f} | {n} |")

    def diff(c1, c2, opt):
        a, _ = cell_overall(c1, opt); b, _ = cell_overall(c2, opt); return a - b

    print("\n=== three-point ordering (seed-avg) ===")
    md.append("\n## Three-point ordering\n")
    if "A" in data and "C" in data:
        line = f"A - C (inversion)   F1 def {diff('A','C',False):+.3f} | opt {diff('A','C',True):+.3f}"
        print(line); md.append(f"- {line}")
    if "C" in data and "B" in data:
        line = f"C - B (crutch drop) F1 def {diff('C','B',False):+.3f} | opt {diff('C','B',True):+.3f}"
        print(line); md.append(f"- {line}")
    seeds = set().union(*[set(data[c]) for c in data])
    for s in sorted(seeds):
        try:
            A = data['A'][s][0]['metrics']['overall']['f1']
            B = data['B'][s][0]['metrics']['overall']['f1']
            C = data['C'][s][0]['metrics']['overall']['f1']
            ok = 'YES' if B < C < A else 'NO'
            print(f"  seed{s}: B {B:.3f} < C {C:.3f} < A {A:.3f}  -> {ok}")
            md.append(f"- seed{s}: B {B:.3f} < C {C:.3f} < A {A:.3f} -> {ok}")
        except (KeyError, IndexError):
            pass

    # --- cardinality modulation (A-C by n_answers bucket, default-threshold detail) ---
    def bucket_f1(cell):
        acc = collections.defaultdict(list)
        for s, (ej, sw, det) in data.get(cell, {}).items():
            if not det:
                continue
            per = collections.defaultdict(list)
            for r in det:
                per[bkey(r["n_answers"])].append(r["f1"])
            for k, v in per.items():
                acc[k].append(statistics.mean(v))
        return {k: statistics.mean(v) for k, v in acc.items()}

    if "A" in data and "C" in data:
        A, C = bucket_f1("A"), bucket_f1("C")
        print("\n=== cardinality modulation: A-C F1 by n_answers (seed-avg, default thr) ===")
        md.append("\n## Cardinality modulation (A-C F1 by n_answers, default threshold)\n")
        md.append("| bucket | A | C | A-C |"); md.append("|---|---|---|---|")
        for k in BUCKETS:
            if k in A and k in C:
                print(f"  {k:6s}  A {A[k]:.3f}  C {C[k]:.3f}  A-C {A[k]-C[k]:+.3f}")
                md.append(f"| {k} | {A[k]:.3f} | {C[k]:.3f} | {A[k]-C[k]:+.3f} |")

    # --- recall-covered subset (WebQSP: answer_coverage present) ---
    sample_det = next((det for c in data for s, (_, _, det) in data[c].items() if det), None)
    if sample_det and "answer_coverage" in sample_det[0]:
        def covered_f1(cell):
            vals = []
            for s, (ej, sw, det) in data.get(cell, {}).items():
                if det:
                    cov = [r["f1"] for r in det if r.get("answer_coverage", 0) > 0]
                    if cov:
                        vals.append(statistics.mean(cov))
            return statistics.mean(vals) if vals else float("nan")
        print("\n=== recall-covered subset (answer_coverage>0): isolates discrimination ===")
        md.append("\n## Recall-covered subset (answer_coverage>0)\n")
        md.append("| cell | F1 (covered) |"); md.append("|---|---|")
        for cell in "ABCD":
            if cell in data:
                f = covered_f1(cell)
                print(f"  {cell}: F1(covered) {f:.3f}")
                md.append(f"| {cell} | {f:.3f} |")
        if "A" in data and "C" in data:
            line = f"A-C on recall-covered = {covered_f1('A')-covered_f1('C'):+.3f}"
            print("  " + line); md.append(f"\n- {line}")

    out = args.out or os.path.join(args.runs_dir, "twin_report.md")
    open(out, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(f"\n[twin] wrote {out}")


if __name__ == "__main__":
    main()
