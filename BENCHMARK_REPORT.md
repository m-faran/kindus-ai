# Kindus benchmark report

The latest shift-left agent renders at commit `68d0d26` (`n = 4`) outperform the matched legacy workflow baseline on `TEB5` (`3.65` versus `3.55`), `TEB_j` (`3.75` versus `3.60`), `Curriculum` (`4.50` versus `4.25`), and `Math` (`4.00` versus `3.75`). Across all ten paired topics, the latest agent renders still trail workflow at `3.20` versus `3.40` `TEB5`. Overall parity remains inconclusive because each topic ran once with same-family judging across separate grading sessions.

## Agent versus workflow

| Scope | Topics | Agent TEB5 | Workflow TEB5 | Agent Math | Workflow Math | Agent wins | Workflow wins | Ties |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shift-left (`68d0d26`) | 4 | 3.65 | 3.55 | 4.00 | 3.75 | 2 (`06`, `07`) | 2 (`02`, `08`) | 0 |
| Pre-shift-left (`16467b4`, `6bb459f`) | 6 | 2.90 | 3.30 | 2.67 | 3.67 | 1 (`01`) | 4 (`03`, `04`, `05`, `10`) | 1 (`09`) |
| All paired topics | 10 | 3.20 | 3.40 | 3.20 | 3.70 | 3 (`01`, `06`, `07`) | 6 (`02`, `03`, `04`, `05`, `08`, `10`) | 1 (`09`) |

Verdict: workflow still leads across all ten topics (`6` wins to `3`, with `1` tie), driven by the six un-regenerated pre-shift-left renders. On the four topics regenerated after shift-left (`68d0d26`), the two engines split wins `2` to `2` while the agent leads on average `TEB5` (`+0.10`), `TEB_j` (`+0.15`), `Curriculum` (`+0.25`), and `Math` (`+0.25`).

## Rubric and limits

Each blind vision judge scores nine criteria on an integer scale from `1` to `5`.

- `TEB5`: mean of `Layout`, `Accuracy`, `Clarity`, `Progression`, and `Polish`.
- `TEB_j`: mean of `Accuracy`, `Depth`, `Progression`, `Polish`, and `Layout` (matches `judge.py`).
- `EduVis`: mean of `Clarity`, `Scaffolding`, and `Progression` (matches `judge.py`).
- `Curriculum` and `Math`: standalone `1` to `5` scores.

Three limits bound these numbers.

- Each topic rendered once (`n = 1`) and received one same-family vision judge pass (`cross_family=False`) at `MediaResolution="medium"`.
- The four `68d0d26` contact sheets were graded across two separate blind sessions (`39543b83` for `02` and `06`, `08745ae9` for `07` and `08`) rather than co-shuffled inside the `20`-video batch (`76d0d7a6`).
- Cohorts mix commits (`4` at `68d0d26`, `5` at `16467b4`, `1` at `6bb459f`). `10_enzyme_activation` hit `budget_exceeded` twice at `68d0d26` without an MP4, `01_linear_slope` at `16467b4` has `2 of 3` scenes, and the workflow baseline for `01_linear_slope` has a blank middle frame.

## Cohort scores

Each agent cohort sits directly next to its matched workflow topics.

| Cohort | n | TEB5 | TEB_j | EduVis | Layout | Accuracy | Clarity | Progression | Polish | Depth | Scaffolding | Curriculum | Math |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agent `68d0d26` (shift-left) | 4 | 3.65 | 3.75 | 3.50 | 3.50 | 4.50 | 3.50 | 3.50 | 3.25 | 4.00 | 3.50 | 4.50 | 4.00 |
| Workflow (same 4 topics) | 4 | 3.55 | 3.60 | 3.58 | 3.75 | 4.00 | 3.75 | 3.25 | 3.00 | 4.00 | 3.75 | 4.25 | 3.75 |
| Agent `16467b4` (remaining 5) | 5 | 3.16 | 3.24 | 3.20 | 3.40 | 3.60 | 3.00 | 3.40 | 2.40 | 3.40 | 3.20 | 3.60 | 2.80 |
| Workflow (same 5 topics) | 5 | 3.44 | 3.56 | 3.47 | 3.40 | 4.40 | 3.40 | 3.00 | 3.00 | 4.00 | 4.00 | 4.40 | 3.80 |
| Agent all (latest per topic) | 10 | 3.20 | 3.28 | 3.20 | 3.30 | 3.70 | 3.10 | 3.30 | 2.60 | 3.50 | 3.20 | 3.80 | 3.20 |
| Workflow all | 10 | 3.40 | 3.48 | 3.47 | 3.50 | 4.00 | 3.50 | 3.10 | 2.90 | 3.90 | 3.80 | 4.20 | 3.70 |

## Per-topic scores

Each topic lists only its latest evaluated agent render and its matched workflow baseline. `dTEB5` shows `agent - workflow`.

| Topic | Engine | Commit | Scenes | TEB5 | dTEB5 | TEB_j | EduVis | Layout | Accuracy | Clarity | Progression | Polish | Depth | Scaffolding | Curriculum | Math |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_linear_slope` | agent | `16467b4` | 2 of 3 | 3.80 | +1.80 | 3.60 | 3.33 | 4 | 5 | 4 | 3 | 3 | 3 | 3 | 4 | 4 |
| `01_linear_slope` | workflow | baseline | 3 of 3 | 2.00 | | 2.20 | 1.67 | 1 | 5 | 2 | 1 | 1 | 3 | 2 | 4 | 4 |
| `02_quadratic_vertex` | agent | `68d0d26` | 3 of 3 | 4.00 | -0.40 | 4.00 | 3.67 | 4 | 5 | 4 | 3 | 4 | 4 | 4 | 5 | 5 |
| `02_quadratic_vertex` | workflow | baseline | 3 of 3 | 4.40 | | 4.40 | 4.00 | 5 | 5 | 4 | 4 | 4 | 4 | 4 | 5 | 4 |
| `03_derivative_tangent` | agent | `16467b4` | 3 of 3 | 3.20 | -1.00 | 3.20 | 3.33 | 4 | 3 | 3 | 4 | 2 | 3 | 3 | 3 | 1 |
| `03_derivative_tangent` | workflow | baseline | 3 of 3 | 4.20 | | 4.20 | 4.67 | 4 | 4 | 4 | 5 | 4 | 4 | 5 | 4 | 4 |
| `04_ohms_law` | agent | `16467b4` | 3 of 3 | 2.60 | -1.20 | 3.00 | 2.67 | 2 | 4 | 2 | 3 | 2 | 4 | 3 | 4 | 3 |
| `04_ohms_law` | workflow | baseline | 3 of 3 | 3.80 | | 3.60 | 3.67 | 4 | 5 | 4 | 3 | 3 | 3 | 4 | 4 | 4 |
| `05_velocity_time` | agent | `16467b4` | 3 of 3 | 2.80 | -1.00 | 3.20 | 2.67 | 3 | 4 | 2 | 3 | 2 | 4 | 3 | 4 | 1 |
| `05_velocity_time` | workflow | baseline | 3 of 3 | 3.80 | | 4.00 | 4.00 | 4 | 4 | 4 | 3 | 4 | 5 | 5 | 5 | 5 |
| `06_hookes_law` | agent | `68d0d26` | 3 of 3 | 3.20 | +0.40 | 3.40 | 2.33 | 3 | 5 | 3 | 2 | 3 | 4 | 2 | 4 | 4 |
| `06_hookes_law` | workflow | baseline | 3 of 3 | 2.80 | | 3.00 | 3.00 | 3 | 3 | 3 | 3 | 2 | 4 | 3 | 4 | 3 |
| `07_boyles_law` | agent | `68d0d26` | 3 of 3 | 4.40 | +1.20 | 4.40 | 4.67 | 4 | 5 | 4 | 5 | 4 | 4 | 5 | 5 | 4 |
| `07_boyles_law` | workflow | baseline | 3 of 3 | 3.20 | | 3.20 | 3.67 | 3 | 3 | 4 | 3 | 3 | 4 | 4 | 4 | 5 |
| `08_ph_scale` | agent | `68d0d26` | 3 of 3 | 3.00 | -0.80 | 3.20 | 3.33 | 3 | 3 | 3 | 4 | 2 | 4 | 3 | 4 | 3 |
| `08_ph_scale` | workflow | baseline | 3 of 3 | 3.80 | | 3.80 | 3.67 | 4 | 5 | 4 | 3 | 3 | 4 | 4 | 4 | 3 |
| `09_population_growth` | agent | `16467b4` | 3 of 3 | 3.40 | 0.00 | 3.20 | 4.00 | 4 | 2 | 4 | 4 | 3 | 3 | 4 | 3 | 5 |
| `09_population_growth` | workflow | baseline | 3 of 3 | 3.40 | | 3.80 | 3.33 | 4 | 4 | 3 | 3 | 3 | 5 | 4 | 5 | 2 |
| `10_enzyme_activation` | agent | `6bb459f` | 3 of 3 | 1.60 | -1.00 | 1.60 | 2.00 | 2 | 1 | 2 | 2 | 1 | 2 | 2 | 2 | 2 |
| `10_enzyme_activation` | workflow | baseline | 3 of 3 | 2.60 | | 2.60 | 3.00 | 3 | 2 | 3 | 3 | 2 | 3 | 3 | 3 | 3 |

## Shift-left batch runtime (`68d0d26`)

Both sequential three-topic batches (`max_concurrency=1`, `max_wall_seconds=1800.0`, `enable_vqa=True`, `use_rag=True`, `enable_tts=True`) ran against isolated databases seeded with `9,681` OpenStax chunks. All ten latest agent MP4s and all ten workflow MP4s pass `ffprobe` (`h264 854x480 15fps`, `aac 24000 Hz mono`).

| Topic | Batch | Status | Scenes | Wall s | Duration s | PRISM | Max freeze s | Reflexions | Tool calls |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `02_quadratic_vertex` | `b1` | `completed` | 3 of 3 | 611.40 | 82.33 | 0 | 0.267 | 6 | 21 |
| `06_hookes_law` | `b1` | `completed` | 3 of 3 | 1809.32 | 92.07 | 0 | 13.733 | 25 | 56 |
| `10_enzyme_activation` | `b1` | `budget_exceeded` | 2 of 3 | 2040.52 | | 2 | 0.267 | 13 | 32 |
| `07_boyles_law` | `b2` | `completed` | 3 of 3 | 1948.33 | 65.27 | 0 | 0.201 | 9 | 33 |
| `10_enzyme_activation` | `b2` | `budget_exceeded` | 2 of 3 | 1973.29 | | 0 | 1.267 | 14 | 40 |
| `08_ph_scale` | `b2` | `completed` | 3 of 3 | 1651.00 | 83.02 | 0 | 0.267 | 8 | 35 |

Upstream API traffic recorded `151` HTTP `200`, `26` HTTP `503`, `0` HTTP `429`, `9` timeouts, and `11` server errors in `b1`, and `187` HTTP `200`, `12` HTTP `503`, `1` HTTP `429`, `12` timeouts, and `8` server errors in `b2`.

## Score drivers and next gaps

- **Shift-left closed the `Math` and `TEB5` gaps on regenerated topics.** Across the four `68d0d26` topics, the agent leads workflow by `+0.10` `TEB5` and `+0.25` `Math`, with `PRISM=0` on all four completed videos.
- **`10_enzyme_activation` hit `budget_exceeded` in both batches.** Each attempt completed `2 of 3` scenes before expiring at `1800.0s` without stitching a partial MP4.
- **Remaining defects are content and polish details.** `08_ph_scale` had a `(25 °5C)` typo, a leaked `Series Completed` label, orphaned arrows, and an arbitrary `Level = 5` y-axis, while `06_hookes_law` held Scene 3 static for `13.733s` without a spring diagram.
- **Six topics still run pre-shift-left renders.** Regenerating `01`, `03`, `04`, `05`, `09`, and `10` on `68d0d26` enables one co-shuffled blind evaluation across all ten topics.

## Reproduce

Run these commands from `/home/faran/AI Projects/Kindus` to execute an isolated `paired_eval` batch without mutating the development `kindus` database.

```bash
./.agents/skills/verify/scripts/control-kindus launch --run-id agent_eval --seed clone
./.agents/skills/verify/scripts/control-kindus doctor --run-id agent_eval

DATABASE_URL="$(.venv/bin/python -c 'import json; print(json.load(open("/tmp/kindus-verify-agent_eval/state.json"))["db_url"])')" \
	.venv/bin/python -u benchmark.py \
	--suite paired_eval \
	--engine agent \
	--topics 02_quadratic_vertex,06_hookes_law,07_boyles_law,10_enzyme_activation \
	--max-concurrency 1 \
	--output-dir /tmp/kindus-verify-evidence/agent_eval/agent \
	--save-videos-dir output/agent_videos \
	--video-suffix _main \
	--no-write-markdown

./.agents/skills/verify/scripts/control-kindus cleanup --run-id agent_eval
```
