# Prediction ledger

Each entry was written down before the corresponding training run, in a dated planning document.
✓ = hit, ✗ = miss, 🟡 = borderline. Misses are reported as misses.

| # | prediction (written before training) | outcome |
|---|---|---|
| 1 | `aux` (irrelevant decoupled facts) is safe/neutral | ✓ at 3 seeds (−0.0052 n.s.; the 2-seed −0.0097 did not survive the third seed) |
| 2 | lessons-only "case B" pattern | ✓ (3/4 components) |
| 3 | `lessonsfull` gain = +0.0200 | ✓ (+0.0196; CI contains the prediction) |
| 4 | selection + lessons stack additively | ✗ → they are substitutes at matched budget |
| P1 | WebQSP: low-cardinality ≫ high under naive target | ✓ |
| P2 | the low−high gap shrinks under target alignment | ✓ (MetaQA −42% under random-gold; WebQSP −84% under expand; two seeds; on MetaQA the gap does not shrink under all or expand) |
| P3 | expand > first | 🟡 (CI touches 0) |
| P4 | harm concentrates in the high-cardinality bucket | ✗ → harm concentrates on the stratum the training composition lacks |
| 7 | WebQSP lessons gain +0.02–0.04 | ✗ (net +0.0095 [−0.0063, +0.0257]; strata +0.027 / +0.027 / −0.019, each interval includes zero) |
| 8 | dose–response of the lesson gain | overall ✓ / components ✗ |
| 9a | full-KG hop-1 Δ = +0.10 in [+0.06, +0.15] (written 2026-07-02); recorded falsifier: Δ ≤ +0.041, i.e. no better than the path-mined lessons | ✓ (+0.1122 [+0.0867, +0.1378]; falsifier not met) |
| 9b | full-KG overall Δ = +0.045 in [+0.025, +0.065] | ✓ (+0.0600 [+0.0474, +0.0730]) |
| 9c | KG-random control lands on the coverage-sufficiency prediction (+0.048; Qwen3-4B pilot, 2 seeds, hop-1) | ✓ (+0.0500 [+0.0275, +0.0733]) |
| 9d | full-KG 2-hop stratum flat, in [−0.01, +0.02] | ✗ (2-hop gain +0.029 [+0.012, +0.047]; its mechanism is not identified, see the appendix) |
| 9e | full-KG 3-hop Δ small, in [0, +0.03] | 🟡 (+0.0383 [+0.0150, +0.0617]; point estimate above the band) |
| 9f | pilot gate: Qwen3-4B full-KG hop-1 Hits@1 at least 0.24 | ✓ (0.263; 2 seeds) |

Rows 9a–9f are the entries of the full-KG plan of 2026-07-02 that have a recorded outcome. The plan
had one further entry, an identity between hop-1 accuracy at full coverage and per-fact recall,
which was not evaluated; its KG-random prediction for Qwen3-8B (+0.033) was tested on Qwen3-4B only.

## Follow-up experiments (run after the main study)

Predictions were written in a dated plan before each launch.

| experiment | prediction | outcome |
|---|---|---|
| same-task generation, closed-book | evidence-trained below plain QA (B − C < 0) | ✓ (−0.039 [−0.051, −0.027]) |
| same-task generation, with evidence | evidence-trained above plain QA (A − D > 0) | ✓ (+0.025 [+0.014, +0.037]) |
| 50% plain-QA mix | closed-book score between the fully coupled arm and plain QA, recovering at least half of the loss; with evidence within 0.03 of the fully coupled arm | ✓ on recovery (+0.042 [+0.029, +0.054] over the fully coupled arm, 107% of the loss) and on the grounded score (−0.001); the mix ended slightly above plain QA (+0.003 n.s.), not below it |
| wrong-content twin (v2, hop- and count-matched) | closed-book difference from plain QA is small; with real evidence it does not exceed plain QA | ✓ (+0.003 [−0.004, +0.011]; −0.648) |

## Controlled arms probing other accounts of the lesson gain (Qwen3-8B, Δ Hits@1, exploratory)

None of these arms improves on plain atomic lessons. Details and definitions are in appendix S9.

| arm | Δ Hits@1 [95% CI] | what it changes |
|---|---|---|
| `path2_ti2` | −0.0165 [−0.0270, −0.0061] vs `lessons` (3 seeds) | explicit two-hop path lessons (two ordered relations, endpoint as target) instead of atomic lessons |
| `lessons[pre1]` | −0.0119 [−0.0219, −0.0025] vs `lessons` (2 seeds) | lessons in a first training stage instead of mixed with the QA rows |
| `lessons_gaterel` | −0.0030 [−0.0100, +0.0041] vs `lessons` (3 seeds) | lessons only for gated source questions |
| `merge_lessons` | development Hits@1 falls with every step of λ; λ = 0 selected | weight-space merging of a QA adapter and a lessons-only adapter |
| `disc` / `discrand` (questions with at least four answers, 2 seeds) | −0.0163 [−0.0334, +0.0008] / −0.0124 [−0.0288, +0.0047] vs `random` [expand] | added multiple-choice rows with frequent-answer distractors; the control draws its distractors at random |

On the same questions, the 15 most frequent wrong first answers of the baseline make up 313 of its
913 errors; under `disc` they make up 244 of 934 and under `discrand` 268 of 929. The targeted
answers are emitted less often, but the number of errors does not fall.
