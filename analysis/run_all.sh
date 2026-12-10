#!/usr/bin/env bash
# Compute the numbers of the paper and appendix from the evaluation files under results/.
#   PY=python bash analysis/run_all.sh      (from anywhere; outputs go to analysis/out/)
# Needs the runs that the pipeline writes under results/ and the MetaQA files that
# src/load_metaqa.py writes. The scripts that read WebQSP runs are started when WebQSP runs are
# present; otherwise they are listed as skipped at the end and the exit status stays 0. The gates
# look for files, because data preparation already creates the (empty) result directories. The
# top-level README says where each run is stored.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
D=analysis
has() { local f; for f in $1; do [ -f "$f" ] && return 0; done; return 1; }   # $1 is a glob; an unmatched glob stays literal and fails -f
has 'results/runs/*/eval_detail.json' || { echo "no runs under results/runs/: the analysis reads the evaluation files that the pipeline writes there (see README.md)"; exit 2; }
[ -f data/metaqa/kg_graph.pkl ] || { echo "data/metaqa/ is missing: run  python src/load_metaqa.py  first (see README.md)"; exit 2; }
WQ=1
for g in 'results/webqsp_runs/*/eval_detail.json' 'results/webqsp_executor_runs/*/eval_detail.json' 'data/webqsp/selection_runs/*.jsonl'; do
  if ! has "$g"; then WQ=0; fi
done
WQD=$WQ
for f in test_simple.json entities.txt qa/qa_test.jsonl mid2name.tsv; do
  if [ ! -f "data/webqsp/$f" ]; then WQD=0; fi
done
N_SKIP=0
SKIPPED=""
skip()  { N_SKIP=$((N_SKIP + 1)); SKIPPED="$SKIPPED  $1: needs $2"$'\n'; }
run()   { PYTHONPATH=src "$PY" "$@"; }
runw()  { if [ "$WQ" = 1 ]; then run "$@"; else skip "$1" "the WebQSP runs"; fi; }
runwd() { if [ "$WQD" = 1 ]; then run "$@"; else skip "$1" "the WebQSP runs and the WebQSP dataset files"; fi; }
mkdir -p "$D/out"
runw src/seed_var.py "$D/out/seed_var.json"
runw src/seed_var_extra.py "$D/out/seed_var_extra.json"
run "$D/bank_stats.py"
runw "$D/bonferroni9.py"
runw "$D/candidate_stats.py"
run "$D/clarify_clause.py"
run "$D/degree_zeroshot_sensitivity.py"
runw "$D/entity_preserving_f1.py"
run "$D/exposure_audit.py"
run "$D/fullkg_build_recount.py"
run "$D/fullkg_hop_seed.py"
run "$D/generation_2x2.py"
run "$D/generation_bonferroni3.py"
run "$D/hop1_edge_taught_gain.py"
run "$D/kqapro_table.py"
run "$D/lesson_bank_counts.py"
run "$D/llama_interaction.py"
runw "$D/mask_composed.py"
run "$D/metric_artifact_buckets.py"
run "$D/metric_artifact_check.py"
run "$D/metric_artifact_table.py"
runw "$D/per_seed_ci.py"
run "$D/precision_table.py"
run "$D/probe_arms.py"
runw "$D/recipe_lr_audit.py"
runwd "$D/scorer_delimiter_stats.py"
runw "$D/selection_gaps.py"
run "$D/sft_tables.py"
runw "$D/threshold_sweep.py"
run "$D/twin_bank_stats.py"
runw "$D/verifier_data_stats.py"
runw "$D/verifier_spec_stats.py"
runw "$D/verifier_tables.py"
runwd "$D/webqsp_lessons.py"
if [ "$N_SKIP" -gt 0 ]; then
  echo
  echo "skipped $N_SKIP script(s):"
  printf '%s' "$SKIPPED"
  echo "analysis/out/ may still hold output that these scripts wrote in an earlier pass."
fi
