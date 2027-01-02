# Kindus benchmark report

The latest shift-left agent renders at commit `68d0d26` (`n = 7`) outperform the matched legacy workflow baseline on `TEB5` (`3.91` versus `3.46`), `TEB_j` (`3.91` versus `3.49`), `EduVis` (`3.81` versus `3.48`), `Curriculum` (`4.71` versus `4.14`), and `Math` (`4.00` versus `3.86`). Across all ten paired topics, the latest agent renders now lead workflow on average `TEB5` (`3.52` versus `3.40`), `TEB_j` (`3.54` versus `3.48`), and `EduVis` (`3.53` versus `3.47`), while workflow still holds `5` topic wins to `4` (with `1` tie). Overall parity remains inconclusive because each topic ran once with same-family judging across separate grading sessions.

## Agent versus workflow

| Scope | Topics | Agent TEB5 | Workflow TEB5 | Agent Math | Workflow Math | Agent wins | Workflow wins | Ties |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shift-left (`68d0d26`) | 7 | 3.91 | 3.46 | 4.00 | 3.86 | 4 (`01`, `04`, `06`, `07`) | 3 (`02`, `03`, `08`) | 0 |
| Pre-shift-left (`16467b4`, `6bb459f`) | 3 | 2.60 | 3.27 | 2.67 | 3.33 | 0 | 2 (`05`, `10`) | 1 (`09`) |
| All paired topics | 10 | 3.52 | 3.40 | 3.60 | 3.70 | 4 (`01`, `04`, `06`, `07`) | 5 (`02`, `03`, `05`, `08`, `10`) | 1 (`09`) |

Verdict: on the seven topics regenerated after shift-left (`68d0d26`), the agent leads workflow `4` wins to `3` and leads on average `TEB5` (`+0.45`), `TEB_j` (`+0.42`), `EduVis` (`+0.33`), `Curriculum` (`+0.57`), and `Math` (`+0.14`). Across all ten topics, the agent leads on average `TEB5` (`+0.12`), while workflow retains a `5` to `4` win count driven by the three un-regenerated pre-shift-left renders (`05`, `09`, `10`).

## Rubric and limits

Each blind vision judge scores nine criteria on an integer scale from `1` to `5`.

- `TEB5`: mean of `Layout`, `Accuracy`, `Clarity`, `Progression`, and `Polish`.
- `TEB_j`: mean of `Accuracy`, `Depth`, `Progression`, `Polish`, and `Layout` (matches `judge.py`).
- `EduVis`: mean of `Clarity`, `Scaffolding`, and `Progression` (matches `judge.py`).
- `Curriculum` and `Math`: standalone `1` to `5` scores.

Three limits bound these numbers.

- Each topic rendered once (`n = 1`) and received one same-family vision judge pass (`cross_family=False`) at `MediaResolution="medium"`.
- The seven `68d0d26` contact sheets were graded across three separate blind sessions (`39543b83` for `02` and `06`, `08745ae9` for `07` and `08`, `f61ce627` for `01`, `03`, and `04`) rather than co-shuffled inside one batch.
- Cohorts mix commits (`7` at `68d0d26`, `2` at `16467b4`, `1` at `6bb459f`). `10_enzyme_activation` hit `budget_exceeded` twice at `68d0d26` without an MP4, and the workflow baseline for `01_linear_slope` has a blank middle frame.

## Cohort scores

Each agent cohort sits directly next to its matched workflow topics.

| Cohort | n | TEB5 | TEB_j | EduVis | Layout | Accuracy | Clarity | Progression | Polish | Depth | Scaffolding | Curriculum | Math |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agent `68d0d26` (shift-left) | 7 | 3.91 | 3.91 | 3.81 | 3.86 | 4.57 | 3.86 | 3.71 | 3.57 | 3.86 | 3.86 | 4.71 | 4.00 |
| Workflow (same 7 topics) | 7 | 3.46 | 3.49 | 3.48 | 3.43 | 4.29 | 3.57 | 3.14 | 2.86 | 3.71 | 3.71 | 4.14 | 3.86 |
| Agent `16467b4` (remaining 2) | 2 | 3.10 | 3.20 | 3.33 | 3.50 | 3.00 | 3.00 | 3.50 | 2.50 | 3.50 | 3.50 | 3.50 | 3.00 |
| Workflow (same 2 topics) | 2 | 3.60 | 3.90 | 3.67 | 4.00 | 4.00 | 3.50 | 3.00 | 3.50 | 5.00 | 4.50 | 5.00 | 3.50 |
| Agent all (latest per topic) | 10 | 3.52 | 3.54 | 3.53 | 3.60 | 3.90 | 3.50 | 3.50 | 3.10 | 3.60 | 3.60 | 4.20 | 3.60 |
| Workflow all | 10 | 3.40 | 3.48 | 3.47 | 3.50 | 4.00 | 3.50 | 3.10 | 2.90 | 3.90 | 3.80 | 4.20 | 3.70 |

## Per-topic scores

Each topic lists only its latest evaluated agent render and its matched workflow baseline. `dTEB5` shows `agent - workflow`.

| Topic | Engine | Commit | Scenes | TEB5 | dTEB5 | TEB_j | EduVis | Layout | Accuracy | Clarity | Progression | Polish | Depth | Scaffolding | Curriculum | Math |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_linear_slope` | agent | `68d0d26` | 3 of 3 | 4.80 | +2.80 | 4.60 | 5.00 | 5 | 5 | 5 | 5 | 4 | 4 | 5 | 5 | 4 |
| `01_linear_slope` | workflow | baseline | 3 of 3 | 2.00 | | 2.20 | 1.67 | 1 | 5 | 2 | 1 | 1 | 3 | 2 | 4 | 4 |
| `02_quadratic_vertex` | agent | `68d0d26` | 3 of 3 | 4.00 | -0.40 | 4.00 | 3.67 | 4 | 5 | 4 | 3 | 4 | 4 | 4 | 5 | 5 |
| `02_quadratic_vertex` | workflow | baseline | 3 of 3 | 4.40 | | 4.40 | 4.00 | 5 | 5 | 4 | 4 | 4 | 4 | 4 | 5 | 4 |
| `03_derivative_tangent` | agent | `68d0d26` | 3 of 3 | 4.00 | -0.20 | 4.00 | 4.00 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 5 | 4 |
| `03_derivative_tangent` | workflow | baseline | 3 of 3 | 4.20 | | 4.20 | 4.67 | 4 | 4 | 4 | 5 | 4 | 4 | 5 | 4 | 4 |
| `04_ohms_law` | agent | `68d0d26` | 3 of 3 | 4.00 | +0.20 | 3.80 | 3.67 | 4 | 5 | 4 | 3 | 4 | 3 | 4 | 5 | 4 |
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

All three sequential batches (`b1`, `b2`, `b3`; `max_concurrency=1`, `enable_vqa=True`, `use_rag=True`, `enable_tts=True`) ran against isolated databases seeded with `9,681` OpenStax chunks. All ten latest agent MP4s and all ten workflow MP4s pass `ffprobe` (`h264 854x480 15fps`, `aac 24000 Hz mono`).

| Topic | Batch | Status | Scenes | Wall s | Duration s | PRISM | Max freeze s | Reflexions | Tool calls |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `02_quadratic_vertex` | `b1` | `completed` | 3 of 3 | 611.40 | 82.33 | 0 | 0.267 | 6 | 21 |
| `06_hookes_law` | `b1` | `completed` | 3 of 3 | 1809.32 | 92.07 | 0 | 13.733 | 25 | 56 |
| `10_enzyme_activation` | `b1` | `budget_exceeded` | 2 of 3 | 2040.52 | | 2 | 0.267 | 13 | 32 |
| `07_boyles_law` | `b2` | `completed` | 3 of 3 | 1948.33 | 65.27 | 0 | 0.201 | 9 | 33 |
| `10_enzyme_activation` | `b2` | `budget_exceeded` | 2 of 3 | 1973.29 | | 0 | 1.267 | 14 | 40 |
| `08_ph_scale` | `b2` | `completed` | 3 of 3 | 1651.00 | 83.02 | 0 | 0.267 | 8 | 35 |
| `01_linear_slope` | `b3` | `completed` | 3 of 3 | 527.67 | 82.81 | 0 | 6.533 | 0 | 17 |
| `03_derivative_tangent` | `b3` | `completed` | 3 of 3 | 793.12 | 72.76 | 0 | 5.467 | 0 | 28 |
| `04_ohms_law` | `b3` | `completed` | 3 of 3 | 676.22 | 61.55 | 0 | 6.200 | 0 | 27 |

Upstream API traffic recorded `151` HTTP `200`, `26` HTTP `503`, `0` HTTP `429`, `9` timeouts, and `11` server errors in `b1`, and `187` HTTP `200`, `12` HTTP `503`, `1` HTTP `429`, `12` timeouts, and `8` server errors in `b2`. Batch `b3` ran via `agent_cli.py` with zero `503`, `429`, or timeout errors in stderr logs.

## Score drivers and next gaps

- **Shift-left closed the `Math` and `TEB5` gaps on regenerated topics.** Across the seven `68d0d26` topics, the agent leads workflow by `+0.45` `TEB5` and `+0.14` `Math`, with `PRISM=0` on all seven completed videos.
- **`b3` lifted all three regenerated topics by `+0.80` to `+1.40` `TEB5`.** `01_linear_slope` rose from `3.80` (`2 of 3` scenes) to `4.80` (`3 of 3`), `03_derivative_tangent` rose from `3.20` (`Math=1`) to `4.00` (`Math=4`), and `04_ohms_law` rose from `2.60` to `4.00`.
- **Remaining defects are visual polish and diagram richness.** `03_derivative_tangent` omitted the secant line in Scene 1, `04_ohms_law` used text cards without a circuit diagram in Scenes 1 and 3, `08_ph_scale` had a `(25 °5C)` typo and leaked `Series Completed` label, and `06_hookes_law` held Scene 3 static for `13.733s`.
- **Three topics still run pre-shift-left renders.** Regenerating `05_velocity_time`, `09_population_growth`, and `10_enzyme_activation` on `68d0d26` enables one co-shuffled blind evaluation across all ten topics.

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
