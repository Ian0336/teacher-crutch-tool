# Teacher, Crutch, or Tool? How Knowledge Graphs Help or Hurt Supervised Fine-Tuning

Code, analysis scripts, prediction ledger, and appendix for the AAAI-27 paper by Yu-Yi Jhang,
Dar-Hsin Dustin Wu, Shih-Hsuan Chiu, and Ming-Syan Chen (National Taiwan University).

- Paper: to appear in the Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27)
- Appendix (the extended material that the paper calls "the appendix"): `appendix/appendix.pdf`

This is a code release. Datasets, model weights and the evaluation files of the reported runs are
not included; "Limits of reproduction" below says what the code can and cannot regenerate.

## Contents

```
src/                       pipeline code: data loading, KG features, subset selection, arm
                           construction, SFT training, evaluation, verifier factorial, same-task
                           generation factorial
analysis/                  scripts that compute the reported numbers from the files the pipeline
                           writes (README.md, run_all.sh)
appendix/appendix.pdf      the appendix
PREDICTIONS.md             predictions written down before the corresponding training runs, with
                           outcomes
requirements.txt           training and evaluation
requirements-analysis.txt  the analysis only
```

## Datasets

The datasets are public and are not part of this repository.

- **MetaQA** (Zhang et al. 2018; official distribution https://github.com/yuyuz/MetaQA): the
  WikiMovies KG and 1/2/3-hop questions. `python src/load_metaqa.py` downloads the copy named by
  `HF_REPO` in `src/config.py` into `data/metaqa/` and builds the graph and the question files.
  The data is released under a Creative Commons licence (CC BY 3.0; the licence file is included
  with the official distribution).
- **WebQSP** (Yih et al. 2016) in the NSM preprocessing (He et al. 2021): download the preprocessed
  release linked from https://github.com/RichardHGL/WSDM2021_NSM and put `train_simple.json`,
  `dev_simple.json`, `test_simple.json`, `entities.txt` and `relations.txt` under `data/webqsp/`.
  Then `python src/webqsp_load.py` writes the question files and `python src/webqsp_names.py`
  writes `mid2name.tsv`; with its default arguments, entity names are recovered from the train and
  dev answer annotations only. That release is for research use and states that the data may not
  be redistributed without permission.
- **KQA Pro** (Cao et al. 2022; official repository https://github.com/shijx12/KQAPro_Baselines):
  the single-answer check in the appendix. `python src/load_kqapro.py` downloads the copy named by
  `KQAPRO_HF_REPO` in `src/config.py`. The dataset is licensed CC BY-SA 4.0.

## Running the pipeline

Environment for training and evaluation: Python 3.11, `pip install -r requirements.txt`, one 32 GB
GPU. The reported runs used PyTorch >= 2.7 with CUDA 12.8 (`cu128` wheels). Recipe of the paper:
LoRA r=16 on the attention projections, three epochs, batch 16, learning rate 1e-4; the exceptions
and the library versions are listed in appendix S10.

The commands below are the ones recorded for the runs behind the main tables; where no command
line was kept (the bank builds of step 5), they are the ones that regenerate the saved training
files. They are given for MetaQA, the primary testbed; WebQSP mirrors the closed-book stages via `src/webqsp_*.py`. The
analyses of the appendix read further runs: the sections below name them and say which settings
differ.

### Data, subsets and arms

```bash
python src/load_metaqa.py            # 1. download and normalize the data, build the graph
python src/align.py --per-hop 3500   # 2. the question pool (3,500 per hop = 10,500), linked to the KG
python src/features.py               # 3. per-question KG features: topology ...
python src/features.py --lqs         #    ... and the spectral table (needed by the lqs_* policies)
python src/selection.py              # 4. training subsets (selection policies, 3,000 questions each)
```

`align.py` without `--per-hop 3500` samples 4,000 questions per hop, which is not the pool of the
paper.

Step 5 builds the bank of each arm from the subset `random` (file names under
`results/selection_runs/`):

```bash
python src/augment.py --policy random --mode split                        # random_split.jsonl
python src/augment.py --policy random --mode split --shuffle-conditions   # random_splitbad.jsonl
python src/augment.py --policy random --mode clarify                      # random_clarify.jsonl
python src/augment.py --policy random --mode clarify --corrupt-facts      # random_clarifybad.jsonl
python src/augment.py --policy random --mode kgexpl                       # random_kgexpl.jsonl
python src/augment.py --policy random --mode aux                          # random_aux.jsonl
python src/augment.py --policy random --mode lessons                      # random_lessons.jsonl
python src/augment.py --policy random --mode lessons --lessons-source pool   # random_lessonsfull.jsonl
python src/metaqa_fullkg_lessons.py build --policy random --tag fullkg    # random_fullkg.jsonl
```

The `coverage` report of `src/metaqa_fullkg_lessons.py` matches canonical phrasings only; the
coverage numbers of the paper come from `analysis/exposure_audit.py`. The probe arms of appendix
S9 are built by `src/augment.py --mode disc` (with `--disc-random-negs` for `discrand`) and
`--mode boundary`, and by `src/metaqa_dpd_ext.py` (see its docstring).

### Training and closed-book evaluation

```bash
python src/run_experiment.py --model Qwen/Qwen3-8B --target expand --epochs 3 --batch-size 16 \
       --eval-per-hop 600 --seeds 0 1 2 --policies <policy ...>
```

The example is the [expand] target; the other arms use `--target all`, `clarify` or `kgexpl`, or
the default `first` (see the table of run stubs below). The selection study of appendix S1 also
has `--target random` (one gold answer drawn at random), and two probe arms of appendix S9 use
`--target disc` and `--target boundary`. Each policy is a file
`results/selection_runs/<policy>.jsonl`. A run is written to
`results/runs/<model>__<policy><suffixes>_seed<s>/`. `src/sft_train.py` builds the suffixes:
`_t<target>` unless the target is `first`, `_e<epochs>` unless the run has three epochs,
`_lr<rate>` and `_n<examples>` when `--lr` or `--max-examples` is passed, `_praw` for the raw
prompt of the verifier, and a few others.

The analysis scripts read the directory names of the reported runs, and for two settings those
names do not follow the rule above:

- **Epochs.** The name records the number of epochs only since 2026-06-12. The [expand] arms of
  the selection study were trained before that date with `--epochs 2`, so their directories carry
  no epoch suffix (appendix S1.4 marks them [e2]); seeds 0 and 1 of `Qwen3-8B__random_texpand` in
  the reported runs are such two-epoch runs. To keep the two apart, the three-epoch baseline of
  the [expand] arms of Tables 2 and 4 was trained under the policy name `random_e3`, a copy of the
  bank `random.jsonl` (likewise `nans_low_strat_e3`):

  ```bash
  cp results/selection_runs/random.jsonl results/selection_runs/random_e3.jsonl
  python src/run_experiment.py --model Qwen/Qwen3-8B --target expand --epochs 3 --batch-size 16 \
         --eval-per-hop 600 --seeds 0 1 2 --policies random_e3
  ```

  With the current code `--epochs 2` writes `<policy>_texpand_e2_seed<s>`.
  `analysis/selection_gaps.py` reads these arms without `_e2`, so rename the directories.

- **Learning rate.** Seeds 0 and 1 of 18 first-target arms of the selection study were trained
  with 2e-4, every other run with 1e-4 (appendix S10 lists them). The name records the rate only
  when `--lr` was passed, and the current default for an 8B model is 1e-4. To repeat those 36
  runs pass `--lr 2e-4` and remove `_lr0.0002` from the directory name: the analysis reads them
  without a rate suffix.

The untrained reference that several analyses read is written by
`python src/eval_metaqa.py --model Qwen/Qwen3-8B`
(`results/runs/eval_zeroshot_Qwen3-8B.json` and `…_detail.json`).

`train_meta.json` in every run directory records the settings of that run.
`analysis/recipe_lr_audit.py` counts the recorded learning rates and lists the arms that have a
seed trained with another rate than 1e-4 (arms whose name carries `_lr` are counted, not listed).

Arms whose training differs from the command above:

- **Same-task generation with evidence** (appendix S12). Build the banks with
  `python src/metaqa_qa_evidence.py build --mode evidence` (also `--mode mix --mix-rate 0.5` and
  `--mode corrupt --match-count`; they write the policies `random_qaev`, `random_qamix` and
  `random_qaevbad2`), then train with the command above plus `--max-in 320 --grad-checkpoint`.
  The default prompt budget of 96 tokens would truncate the evidence block. To evaluate a run
  with the evidence block in the prompt:
  `python src/metaqa_qa_evidence.py eval --run results/runs/<run> --model Qwen/Qwen3-8B`.
  `analysis/generation_2x2.py` also reads the two copy references that
  `python src/metaqa_qa_evidence.py reference` writes (`reference_first_cap20`,
  `reference_all_cap20`; no model is involved).
- **Full-pool control of Table 4** (`pool_original`). Its bank is the aligned pool itself, in the
  same order, written as a selection file:

  ```bash
  python - <<'EOF'
  import json
  with open("results/aligned/aligned_train.jsonl") as f, \
       open("results/selection_runs/pool_original.jsonl", "w") as out:
      for line in f:
          r = json.loads(line)
          out.write(json.dumps({k: r[k] for k in ("qid", "hop", "question", "answers")},
                               ensure_ascii=False) + "\n")
  EOF
  ```

- **Lessons-only adapter of the merge probe** (appendix S9, `src/merge_eval.py`). Its bank
  `random_lessons_only.jsonl` holds the lesson rows of `random_lessons.jsonl`, in the same order:
  the rows whose `qid` contains `#les`.

### Verifier factorial

The verifier is trained on yes/no rows (a question, one candidate answer and, in the evidence
version, the path that leads to it), then evaluated in the four cells (A, B, C, D = trained with or without path evidence x tested with or without). On
MetaQA, for seed `S`:

```bash
# training rows, with and without evidence
python src/metaqa_path_exec.py build-verifier-data --policy random --top-k-paths 3 \
       --candidate-cap-per-path 64 --pos-per-q 4 --neg-per-q 8
python src/metaqa_path_exec.py build-verifier-data --policy random --top-k-paths 3 \
       --candidate-cap-per-path 64 --pos-per-q 4 --neg-per-q 8 --evidence none

# the two verifiers
python src/sft_train.py --model Qwen/Qwen3-8B --prompt raw --seed $S --epochs 3 --batch-size 4 \
       --grad-checkpoint --max-in 192 --max-out 4 \
       --subset results/selection_runs/random_pathverifier.jsonl --run-name random_pathverifier
python src/sft_train.py --model Qwen/Qwen3-8B --prompt raw --seed $S --epochs 3 --batch-size 4 \
       --grad-checkpoint --max-in 192 --max-out 4 \
       --subset results/selection_runs/random_pathverifier_noev.jsonl --run-name random_pathverifier_noev

# one cell: here A (trained with evidence, tested with evidence)
python src/metaqa_path_exec.py eval --model Qwen/Qwen3-8B \
       --verifier-run results/runs/Qwen3-8B__random_pathverifier_praw_seed$S \
       --verifier-mode logit --score-threshold 0 --sweep-thresholds=-4,-3,-2,-1,0,1,2,3,4 \
       --eval-evidence path --n-per-hop 600 --top-k-paths 3 --candidate-cap-per-path 64 \
       --batch-size 32 --run-name twin_trainEV_testEV_seed$S
```

The other cells change `--verifier-run` (the `_noev` adapter for C and D), `--eval-evidence`
(`none` for B and C) and `--run-name` (`twin_train{EV,NOEV}_test{EV,NOEV}_seed$S`). Always pass
`--run-name`: the default output name does not include the cell, so two cells would overwrite
each other.

WebQSP has its own script and options. Its candidates come from a directed search of the
two-hop neighbourhood of the topic entity (each candidate keeps the first path that reaches it,
and candidates are ordered by distance, then path, before the cap), not from ranked relation
paths, and its training files are under `data/webqsp/selection_runs/`:

```bash
python src/webqsp_selection.py       # writes the subsets random, nans_low, nans_high
python src/webqsp_exec_probe.py build-verifier-data --policy random --max-hops 2 \
       --pos-per-q 4 --neg-per-q 8
python src/webqsp_exec_probe.py build-verifier-data --policy random --max-hops 2 \
       --pos-per-q 4 --neg-per-q 8 --evidence none

python src/sft_train.py --model Qwen/Qwen3-8B --prompt raw --seed $S --epochs 3 --batch-size 4 \
       --grad-checkpoint --max-in 192 --max-out 4 \
       --subset data/webqsp/selection_runs/random_execverifier.jsonl \
       --run-name webqsp_random_execverifier
python src/sft_train.py --model Qwen/Qwen3-8B --prompt raw --seed $S --epochs 3 --batch-size 4 \
       --grad-checkpoint --max-in 192 --max-out 4 \
       --subset data/webqsp/selection_runs/random_execverifier_noev.jsonl \
       --run-name webqsp_random_execverifier_noev

python src/webqsp_exec_probe.py eval --model Qwen/Qwen3-8B \
       --verifier-run results/runs/Qwen3-8B__webqsp_random_execverifier_praw_seed$S \
       --split test --max-hops 2 --candidate-cap 128 \
       --verifier-mode logit --score-threshold 0 --sweep-thresholds=-4,-3,-2,-1,0,1,2,3,4 \
       --eval-evidence path --batch-size 32 --run-name wq_twin_trainEV_testEV_seed$S
```

The WebQSP cells are named `wq_twin_train{EV,NOEV}_test{EV,NOEV}_seed$S`.

The controls of appendix S3 read further evaluation runs of the same adapters. Each is the cell
command of its dataset with the change below, under the run name given:

| run name | change to the cell command |
|---|---|
| `<cell>_dump`, four cells, both datasets | add `--dump-scores` (writes `candidate_scores.jsonl`, the per-candidate scores) |
| `twin_train…_test…_seed<s>_rescore`, four MetaQA cells | none: a repeat of the cell, to check that the scores are returned again |
| `twin_train{EV,NOEV}_testSHUF_seed<s>`, `wq_twin_train{EV,NOEV}_testSHUF_seed<s>` | `--eval-evidence shuffled` |
| `wq_twin_train{EV,NOEV}_testSHUFM_seed<s>` (WebQSP only) | `--eval-evidence shuffled_matched` |
| `twin_train{EV,NOEV}_testMASK30_m0_seed<s>`, `wq_twin_train{EV,NOEV}_testMASK30_m0_seed<s>` | `--eval-evidence masked --mask-rate 0.3 --mask-seed 0` |
| `template_top3_cap64_n600`, `template_top1_cap64_n600` (MetaQA, no verifier) | no `--verifier-run` and no verifier options; `--top-k-paths 3` or `1` |
| `test_h2_dir_unfiltered` (WebQSP, no verifier) | no `--verifier-run` and no verifier options |
| `llama_twin_train{EV,NOEV}_test{EV,NOEV}_seed<s>` (MetaQA) | `--model meta-llama/Llama-3.1-8B-Instruct` and the Llama verifiers, trained with the same command (`Llama-3.1-8B-Instruct__random_pathverifier{,_noev}_praw_seed<s>`) |

Decision rule and metric. Candidates on MetaQA come from executing the three top-ranked relation
paths (at most 64 candidates per path); on WebQSP they are the named entities within two directed
hops of the topic entity (at most 128 per question). A candidate is accepted iff
logit(yes) - logit(no) >= 0. On MetaQA, when no candidate is accepted, the candidates of the
top-ranked path are returned (`--verifier-fallback top1`, the default); WebQSP has no fallback.
At most 128 accepted names are joined with " | " and scored by `score_one` in
`src/eval_metaqa.py`, which splits answers on delimiters; the metric is the per-question set-F1
against the gold answers, macro-averaged. Appendix S3 gives the rule in full and the sensitivity
of the scores to the fallback and to the delimiter split (`analysis/verifier_tables.py`,
`analysis/entity_preserving_f1.py`).

### KQA Pro

The two families of appendix S8 use 600 training questions and Qwen3-8B, which are not the
defaults of the scripts:

```bash
python src/kqapro_align.py           # question pool, linked to the KG (see "Limits of reproduction")
python src/kqapro_features.py        # topology features
python src/kqapro_lqs.py             # spectral features
# mixed answer types, one seed
python src/kqapro_selection.py --budget 600
python src/kqapro_run.py --model Qwen/Qwen3-8B --seeds 0
# entity answers only, two seeds
python src/kqapro_selection.py --budget 600 --entity-only
python src/kqapro_run.py --model Qwen/Qwen3-8B --seeds 0 1 --entity-only
```

Both families write their training subsets to the same file names, so run selection and training
of one family before the other. The zero-shot references:
`python src/kqapro_eval.py --model Qwen/Qwen3-8B` and
`python src/kqapro_eval.py --model Qwen/Qwen3-8B --entity-only --tag zeroshot_eo_Qwen3-8B`.

### Where a run is stored

The arm names of the paper map to these run stubs. `ARMS` and `CONTRASTS` in
`analysis/sft_tables.py` list the arms of the closed-book tables with the matched baseline of
every contrast; `analysis/generation_2x2.py` and `analysis/probe_arms.py` name the runs of the
generation factorial and of the probe arms (`disc` and `discrand` both end in `_tdisc`).

| arm in the paper | stub (Qwen3-8B, seeds 0 to 2) |
|---|---|
| `random` [expand], the baseline of the [expand] arms | `random_e3_texpand` |
| `random` [all], the baseline of the [all] arms | `random_tall` |
| `split`, `splitbad` | `random_split`, `random_splitbad` |
| `clarify`, `clarifybad` | `random_clarify_tclarify`, `random_clarifybad_tclarify` |
| `kgexpl` | `random_kgexpl_tkgexpl` |
| `lessons`, `lessonsfull`, `fullkg` | `random_lessons_texpand`, `random_lessonsfull_texpand`, `random_fullkg_texpand` |
| `aux` | `random_aux_texpand` |
| same-task generator: evidence-trained, 50% mix, wrong-content twin | `random_qaev_texpand`, `random_qamix_texpand`, `random_qaevbad2_texpand` |

The Llama-3.1-8B-Instruct runs use the same stubs with the model prefix
`Llama-3.1-8B-Instruct__` (their [expand] baseline is `random_texpand`, trained for three epochs;
seeds 0 and 1).

| other results | directory |
|---|---|
| verifier cells on MetaQA | `results/executor_runs/twin_train{EV,NOEV}_test{EV,NOEV}_seed<s>/`; the Llama verifier has the prefix `llama_twin_` |
| verifier cells on WebQSP | `results/webqsp_executor_runs/wq_twin_train{EV,NOEV}_test{EV,NOEV}_seed<s>/` |
| generation with evidence in the prompt at test time | `results/qa_evidence_evals/<run>__ev20_in320/` |
| WebQSP and KQA Pro closed-book runs | `results/webqsp_runs/`, `results/kqapro_runs/` |
| seeds added after acceptance (reported in the appendix) | `results/post_acceptance/runs/`, `results/executor_runs/post_acceptance/`, `results/webqsp_executor_runs/post_acceptance/` |

Two names in the code differ from the paper: the atomic lessons are called DPD (decoupled path
distillation) in comments and file names, and the verifier factorial is called the grounding twin.

## Analysis

The scripts in `analysis/` compute the numbers of the paper and the appendix from the files that
the pipeline writes under `results/`: the per-question evaluation file (`eval_detail.json`), the
summary (`eval.json`) and the training metadata (`train_meta.json`, `adapter_config.json`) of each
run, the candidate-score dumps of the verifier, the aligned training pool, and the training
banks. They load no model and need no GPU; with all runs in place the whole set takes about two
minutes on a laptop.

The evaluation files of the reported runs are not distributed with this repository, so the
scripts read the output of your own runs, in the directories listed above.

```bash
pip install -r requirements-analysis.txt   # numpy, networkx, tokenizers, huggingface_hub
bash analysis/run_all.sh                   # prints the tables and writes analysis/out/*.json
```

`analysis/README.md` says what each script computes. Each script can also be run on its own:
`PYTHONPATH=src python analysis/sft_tables.py`. The scripts expect the complete set of reported
runs. Most stop at the first file they cannot open, and `run_all.sh` stops with them; a few
leave out what is missing and go on (`sft_tables.py` prints `[missing]` for an arm without
runs), so compare the printed tables with the paper before relying on a partial pass.

15 of the 34 commands read WebQSP runs, among them `verifier_tables.py`, which computes the
verifier cells of Table 3 for both datasets. `run_all.sh` runs them when WebQSP runs are present (evaluation files under
`results/webqsp_runs/` and `results/webqsp_executor_runs/`, training files under
`data/webqsp/selection_runs/`) and otherwise lists them as skipped. Two of the 15
(`scorer_delimiter_stats.py`, `webqsp_lessons.py`) also read the WebQSP dataset files. The gate is
all or nothing: with only part of the WebQSP runs, start the scripts you need one by one. A
skipped script does not remove the file it wrote to `analysis/out/` in an earlier pass.

One table is not computed by `analysis/`: the policy inventory of appendix S1.4 is the output of
`python src/stats.py --model Qwen3-8B --baseline 'random_e3 [expand]'`, run on 2026-06-14 over
the 111 arms that existed then. It needs `matplotlib` and `pandas` in addition to the analysis
requirements (both are in `requirements.txt`). `stats.py` pools every run directory it finds
and draws all rows from one random generator, so arms trained later add rows and shift the
intervals of the others. It labels an arm from `train_meta.json`: a run repeated with an
explicit `--lr` is listed as a separate `[lr…]` arm.

Apart from that, `src/stats.py`, `src/compare.py`, `src/seed_ci.py` and `src/twin_report.py` are
working tools used during the project, not the source of the reported numbers. Without
`--baseline`, `stats.py` pairs an arm with the `random` run of the same target suffix, which is
not the pairing of the paper for `split` and `clarify`; `seed_ci.py` needs the Qwen, Llama and
WebQSP runs together.

## Limits of reproduction

The repository holds the final state of the code. Some of the reported runs were produced by an
earlier state and cannot be regenerated exactly, and one group cannot be regenerated at all:

- **Optimizer kernel.** Runs trained before 2026-06-18 used the library default optimizer
  (`adamw_torch_fused` in the environment of the paper). Since that date `src/sft_train.py` passes
  `adamw_torch`, and its `--optim` option does not offer the fused kernel. Both are AdamW with the
  same hyperparameters; the results differ slightly (appendix S10: Hits@1 0.2489 with the default
  kernel and 0.2417 with the pinned one for seed 0 of `random` [expand]). The seeds added after
  acceptance were trained with the kernel of the seeds they extend.
- **Aligned paths.** `src/align.py` stores up to five connecting paths per question, taken in an
  order that depends on Python's string hashing, and the hash seed of the reported alignment was
  not recorded. A fresh alignment reproduces the question pool exactly (`--per-hop 3500`, seed
  0). In a check on 600 pool questions it gave the stored path counts for 592 of them, and the
  stored example paths for about half. What is built from those example paths therefore cannot
  be regenerated row for row: the arms `lessons`, `lessonsfull` and `kgexpl`, the two-hop path
  lessons and the `boundary` arm of appendix S9, and the ranking of relation paths per question template that the
  MetaQA verifier and the same-task evidence rule take from them
  (`load_template_paths` in `src/metaqa_path_exec.py`). Set `PYTHONHASHSEED` to make your own
  alignment repeatable.
- **First wrong-content twin.** The footnote of appendix S12 reports a first version (v1) of the
  wrong-content bank that was built with a bug. The bug is fixed in `src/metaqa_qa_evidence.py`,
  so `build --mode corrupt` now writes a hop-matched twin under the same file name
  (`random_qaevbad.jsonl`), not the v1 bank; `analysis/bank_stats.py` and
  `analysis/generation_2x2.py` treat that file as v1.
- **KQA Pro, stratified family.** `analysis/kqapro_table.py` expects a third family of runs
  (`diff_stratified` and the `*_strat` policies) from an earlier round; the selector of that round
  is not part of this repository, and the script stops without those runs.
- **KQA Pro, question pool.** The reported pool has 5,060 questions. The options with which
  `src/kqapro_align.py` drew it were not recorded, and its defaults give a different pool
  (7,500 questions).
- **Dataset and model revisions.** The loaders download the current revision of the dataset
  copies named in `src/config.py`, and the base models by name; no revision is pinned.
- **Seeds added after acceptance** are read from the `post_acceptance` directories listed above.
  They were written to separate directories so that they stay apart from the runs behind the
  tables of the main text (`--out-root` of `src/sft_train.py` for the training runs).

## Known issues in the code

The code is released as it was run for the paper and is left unchanged, so that it stays the
record of the reported runs. The points below were found after the release. Each says what is
known about its effect on the reported runs.

- **Node cap of the path executor.** `execute_signature` in `src/metaqa_path_exec.py` stops a
  step at 5,000 nodes, and the flag that records this is not reset for the following steps: once
  a step reaches the cap, each later step of that path expands only its first node. With the
  settings of the verifier factorial (three paths, 64 candidates per path) this shortens the
  candidate list of 23 of the 1,800 evaluation questions and of 40 of the 3,000 training
  questions of the verifier, all of them three-hop; the share of gold answers among the
  candidates is the same with and without it (0.9899 on the evaluation questions). With the
  settings of the same-task evidence (top path, 20 names) it changes the list of 3 evaluation
  and 4 training questions. The reported numbers were produced with this behaviour and were not
  measured again with a corrected executor.
- **Adapter merging.** `src/merge_eval.py` merges the two adapters with the `linear` rule of
  PEFT, which combines their low-rank factors: for a weight above zero the result is the
  weighted sum of the two updates plus cross terms between their factors, not the sum alone
  (`combination_type="cat"` gives the sum). Appendix S9 describes the arm as run.
- **`--lesson-weight`.** This option of `src/sft_train.py` has no effect: the Trainer removes
  the weight column before batching, so every row is weighted 1. Four WebQSP runs with weights
  0.5 and 0.2 gave the same predictions as the unweighted runs. No reported result uses the
  option.
- **Wording of the WebQSP lessons.** `src/webqsp_lessons.py` words a lesson as "what is the
  <last part of the relation name> of <entity>" and skips a lesson whose question text is
  already in the bank. For a path of two relations through an unnamed node only the second
  relation is worded; 70.3% of the 21,258 lessons of the reported bank are such paths. Facts
  with different relation paths can therefore share one question text. In the subgraphs of the
  test and development splits about 30% of the distinct (entity, relation path) facts share
  their question text with another fact, and for 43 to 46% of the shared texts the facts have
  different answers. The training split, from which the bank is built, was not measured.
- **Score of the verifier.** The token sets for "yes" and "no" in `score_yes_no_logits`
  (`src/metaqa_path_exec.py`) both contain the line-break token, the first token of "\nyes"
  and of "\nno". The sign of the score, and with it every decision at threshold 0, is not
  affected. The size of the score can be, because the shared probability is added to both
  sides, so the threshold sweep of appendix S3.5 is over this score and not over an exact
  log-odds.
- **Order of the KQA Pro graph.** `src/load_kqapro.py` adds the edges from a set, so their
  order, and the example paths that `src/kqapro_align.py` stores, depend on Python's string
  hashing, as for MetaQA above.
- **Run names.** A run directory name holds the policy, the target, the learning rate when one
  is passed, the epochs when they are not three, and the seed. It does not hold `--expand-k`,
  `--batch-size`, the token budgets or the optimizer, and `--skip-done` only checks that
  `eval.json` exists: change such a setting under a new `--run-name` or `--out-root`.
  `src/kqapro_run.py` looks for the trained run under the three-epoch name whatever `--epochs`
  says, and `src/run_experiment.py --skip-done` does not find runs trained with
  `--prompt kqapro`.
- **`src/reeval.py`** rewrites `eval.json` and `eval_detail.json` of every run that matches,
  with the closed-book MetaQA prompt and 24 new tokens. Give it `--glob`, and
  `--max-new-tokens 192` for the `clarify`, `kgexpl` and `boundary` arms; do not run it over
  the raw-prompt verifier adapters, which are stored in the same directory.
- **Library versions.** `requirements.txt` gives lower bounds. Qwen3 needs `transformers` 4.51
  or later; appendix S10 lists the versions recorded for the reported runs.

## Seeds and statistics

The main arms have three training seeds on Qwen3-8B and two for the verifier and the Llama arms;
the KQA Pro check has one or two seeds per family, and the probe arms of appendix S9 two or
three. The
effects reported for the main arms are same-target paired bootstraps over shared evaluation
questions (per-question scores averaged across seeds, 10,000 resamples, 95% intervals); the
KQA Pro deltas are differences of seed means without an interval. Between-seed spread and
seed-level intervals are in the appendix. Runs added after acceptance are labelled as such there.

## Predictions

`PREDICTIONS.md` lists the predictions and their outcomes, including the misses. They were
written down before the corresponding training runs, in dated planning documents.

## Citation

```bibtex
@inproceedings{jhang2027teacher,
  title     = {Teacher, Crutch, or Tool? How Knowledge Graphs Help or Hurt Supervised Fine-Tuning},
  author    = {Jhang, Yu-Yi and Wu, Dar-Hsin Dustin and Chiu, Shih-Hsuan and Chen, Ming-Syan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {To appear}
}
```

## Licence

The code in this repository is released under the MIT License (see `LICENSE`). The datasets remain
under their own terms (see Datasets).
