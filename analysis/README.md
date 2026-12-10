# Analysis scripts

Each script computes numbers of the paper or the appendix from the files that the pipeline writes
under `results/`. None loads a model. `run_all.sh` runs them all and writes JSON files to
`analysis/out/`. The top-level README says where each run is stored.

| script | what it computes |
|---|---|
| `bank_stats.py` | Properties of the same-task generation training banks (appendix S12), from the saved bank files only. |
| `bonferroni9.py` | Bonferroni-adjusted intervals for the retrospective family of nine contrasts. |
| `candidate_stats.py` | Candidate-set facts for appendix S3, from the saved verifier evaluations only. |
| `clarify_clause.py` | Clause-copy diagnostic for the output-coupled arm (Section 5 of the paper). |
| `common.py` | Shared helpers for re-deriving the reported numbers from saved result files. |
| `degree_zeroshot_sensitivity.py` | Degree / zero-shot sensitivity of the full-KG 2-hop gain (exploratory; saved predictions and the MetaQA dataset files). |
| `entity_preserving_f1.py` | Sensitivity of the verifier set-F1 to the scorer's delimiter split (appendix S3). |
| `exposure_audit.py` | Coverage / exact-exposure audit of the full-KG lesson arm (offline, no model calls). |
| `fullkg_build_recount.py` | Re-run the full-KG lesson builder's loop WITHOUT writing anything, to recount what the build log reported (appendix S5): KG groups, lessons kept, groups dropped, lessons whose first phrasing equalled an evaluation question (and were therefore reworded), and paraphrase fallbacks overall. Also checks that the questions and answers of the regenerated lessons equal those of the saved bank, in the same order. |
| `fullkg_hop_seed.py` | Seed-level view of the full-KG gain per hop (appendix S11.1): arm seed s minus baseline seed s on the hop's 600 questions, mean, SD (ddof=1) and the seed-level t interval (df = 2). |
| `generation_2x2.py` | Same-task generation factorial (post-submission): train with/without retrieved evidence x test closed-book/with evidence, plus the 50% plain-QA mix and the wrong-content twins. |
| `generation_bonferroni3.py` | Same-task generation factorial: the three contrasts named before launch (B-C, A-D, mix closed-book minus B) with Bonferroni-adjusted intervals for a family of three (appendix S12). |
| `hop1_edge_taught_gain.py` | Hop-1 gain of the lesson arms on the evaluation questions whose needed fact was taught, under the canonical-template coverage rule, which gives the coverage of the two path-mined banks (8.0% / 27.2%); the 99.8% of the full-KG bank is computed by exposure_audit.py. |
| `kqapro_table.py` | KQA Pro single-answer check: per-policy Hits@1 and Entity-F1 with deltas vs the matched random subset. |
| `lesson_bank_counts.py` | Sizes of the lesson banks and training cost (appendix S4, S5). Offline: bank files and train_meta.json. |
| `llama_interaction.py` | Interaction (A-D)-(B-C) for the Llama-3.1-8B-Instruct MetaQA verifier factorial (Table 3, row 3), and, as a self-check, the same quantity for the Qwen MetaQA row (published +0.245 [+0.230,+0.260]). Same procedure as the other scripts: seed-averaged per-question set-F1, paired by qid, question bootstrap. |
| `mask_composed.py` | 30% path masking for mask seeds 0/1/2, composed offline from the full candidate-score dumps. |
| `metric_artifact_buckets.py` | S1.3 companion: where does the first -> all set-F1 gain sit by answer-set cardinality? Qwen3-8B, random [first] vs random [all], three seeds, per-question set-F1 from eval_detail.json. |
| `metric_artifact_check.py` | Check of the S1.3 metric-artifact table (first -> all target), from saved evaluations only. |
| `metric_artifact_table.py` | Rows of the S1.3 metric-artifact table with the seeds and the learning rate of each row. |
| `per_seed_ci.py` | Per-seed contrasts with a question-level bootstrap interval for each training seed (appendix S11). |
| `precision_table.py` | Precision next to Hits@1 for the arms of Tables 2-5 and the generation arms, each against its matched baseline (appendix S1.5). Precision = share of distinct emitted answers that are gold. Per-question scores averaged over seeds, paired by qid, 10,000 question bootstraps. |
| `probe_arms.py` | S9: the arms that probe other accounts of the lesson gain, and the Qwen3-4B pilot of the full-KG plan (rows 9c and 9f of PREDICTIONS.md). |
| `recipe_lr_audit.py` | Learning rate recorded for every Qwen3-8B / Llama run (appendix S10, S1), from train_meta.json. |
| `scorer_delimiter_stats.py` | What the answer-splitting rule of the scorer does to names that contain a delimiter (appendix S2). |
| `selection_gaps.py` | Section 4 / S1.1 target sweep: low-minus-high cardinality gap in Hits@1 by supervision target, with the seeds 0-1 used when the analysis was first run and with every available seed. |
| `sft_tables.py` | Closed-book SFT arms (Tables 2, 4, 5 of the paper): absolute Hits@1 and paired deltas. |
| `threshold_sweep.py` | Acceptance-threshold sweep of the verifier factorial (threshold on logit(yes) - logit(no)). |
| `twin_bank_stats.py` | How the corrupted twins differ from the faithful coupled arms, from the saved training banks (appendix S4.1). Offline; uses the tokenizer file saved with a Qwen3-8B run for token counts. |
| `verifier_data_stats.py` | Verifier training-set sizes for appendix S3.2, from the saved training files and their metadata. |
| `verifier_spec_stats.py` | Verifier specification details for appendix S3 (offline; saved evaluations, score dumps and training banks only). |
| `verifier_tables.py` | Path-verifier factorial (Table 3) and its controls, from saved evaluations only. |
| `webqsp_lessons.py` | WebQSP lessons (appendix S6), from saved evaluations, the lesson bank and the WebQSP dataset files. |
