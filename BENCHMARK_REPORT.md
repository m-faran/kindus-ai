# Kindus autonomous agent video benchmark report

## Verdict

The latest Kindus agent videos at commit `16467b4` trail the legacy workflow baseline on a single-pass blind vision evaluation (`cross_family=False`, `n = 1`), and overall parity remains **inconclusive** due to single-trial variance and same-family judging.

Across the six videos rendered at `16467b4`, the agent scored `3.00` TEB5, `3.07` TEB (`judge.py` formula), `3.00` EduVis, `3.50` Curriculum, and `2.50` Math. On the same six topics, the legacy workflow baseline scored `3.50` TEB5, `3.60` TEB (`judge.py`), `3.50` EduVis, `4.33` Curriculum, and `3.67` Math. Across all ten paired topics on disk (`6` at `16467b4`, `3` at `6bb459f`, `1` at `7deb32b`), the agent scored `2.74` TEB5 against `3.40` TEB5 for the workflow baseline (`1` agent win, `8` workflow wins, `1` tie).

Relative to the matched workflow baseline, the `16467b4` batch closed nearly half of the earlier TEB5 gap. The four older agent renders trailed their matched workflow videos by `-0.90` TEB5 (`2.35` versus `3.25`), while the six `16467b4` renders trailed their matched workflow videos by `-0.50` TEB5 (`3.00` versus `3.50`) and eliminated `[SCENE_TASK]` placeholder badges entirely.

Four limits bound this conclusion:

- Each topic rendered once (`n = 1`) and received one same-family vision judge pass (`cross_family=False`), so run-to-run and cross-vendor variance are unmeasured.
- Top-right scene badge formatting differs between the two engines, creating a minor visual tell even with shuffled sanitized labels.
- Two agent videos are partial `2`-of-`3`-scene renders (`01_linear_slope_16467b4.mp4` and `06_hookes_law_pr06.mp4`), and one workflow video (`01_linear_slope.mp4`) has a blank black middle frame.
- Older and latest agent cohorts cover different topics (`n = 4` versus `n = 6`), so raw cohort differences mix code changes with topic difficulty.

## Measured artifacts

All ten agent MP4 files and all ten workflow MP4 files pass `ffprobe` inspection with `h264` video at `854x480` and `15` frames per second plus `aac` mono audio at `24000` Hz.

| Topic | Agent file | Commit | Scenes | Agent bytes | Agent duration in s | Workflow bytes | Workflow duration in s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `01_linear_slope` | `output/agent_videos/01_linear_slope_16467b4.mp4` | `16467b4` | 2 of 3 | 731,067 | 39.11 | 558,346 | 31.73 |
| `02_quadratic_vertex` | `output/agent_videos/02_quadratic_vertex_pr06.mp4` | `6bb459f` | 3 of 3 | 1,158,596 | 61.89 | 431,646 | 23.47 |
| `03_derivative_tangent` | `output/agent_videos/03_derivative_tangent_16467b4.mp4` | `16467b4` | 3 of 3 | 1,137,098 | 60.73 | 561,616 | 28.53 |
| `04_ohms_law` | `output/agent_videos/04_ohms_law_16467b4.mp4` | `16467b4` | 3 of 3 | 1,102,091 | 59.42 | 668,406 | 35.13 |
| `05_velocity_time` | `output/agent_videos/05_velocity_time_16467b4.mp4` | `16467b4` | 3 of 3 | 1,095,749 | 58.60 | 666,693 | 34.96 |
| `06_hookes_law` | `output/agent_videos/06_hookes_law_pr06.mp4` | `6bb459f` | 2 of 3 | 922,084 | 49.93 | 637,666 | 30.67 |
| `07_boyles_law` | `output/agent_videos/07_boyles_law_pr05b.mp4` | `7deb32b` | 3 of 3 | 1,045,372 | 48.97 | 565,054 | 28.40 |
| `08_ph_scale` | `output/agent_videos/08_ph_scale_16467b4.mp4` | `16467b4` | 3 of 3 | 1,818,712 | 88.96 | 1,045,901 | 55.61 |
| `09_population_growth` | `output/agent_videos/09_population_growth_16467b4.mp4` | `16467b4` | 3 of 3 | 1,402,071 | 74.27 | 732,823 | 39.20 |
| `10_enzyme_activation` | `output/agent_videos/10_enzyme_activation_pr06.mp4` | `6bb459f` | 3 of 3 | 1,181,778 | 57.27 | 612,779 | 33.00 |

Agent videos run roughly `1.6x` to `2.6x` longer than workflow videos (`39.11s` to `88.96s` versus `23.47s` to `55.61s`) because `BeatClock` aligns each visual beat to its Kokoro TTS narration segment.

## Blind evaluation results

### Evaluation setup

One blind vision judge subagent (`76d0d7a6-4e61-4eec-b9f4-d5f2dcb48090`, same model family, `cross_family=False`, `n = 1`) graded all `20` shuffled `2x2` contact sheets (`A` through `T`) in a single pass at `MediaResolution="medium"`. Contact sheets came from `visual_qa.extract_contact_sheet` with exact `scene_durations` for `01`, `02`, `03`, `04`, `05`, `06`, `08`, `09`, and `10` agent videos, and `expected_scenes=3` for `07_boyles_law_pr05b.mp4` and all ten workflow videos.

Each criterion uses an integer `1` to `5` scale. `TEB5` is the mean of `Layout`, `Accuracy`, `Clarity`, `Progression`, and `Polish`. `TEB_j` matches `judge.py` (`(Accuracy + Depth + Progression + Polish + Layout) / 5`). `EduVis` matches `judge.py` (`(Clarity + Scaffolding + Progression) / 3`). `Curriculum` and `Math` are standalone `1` to `5` scores.

### Cohort aggregates

| Cohort | Videos | TEB5 | TEB_j | EduVis | Layout | Accuracy | Clarity | Progression | Polish | Depth | Scaffolding | Curriculum | Math |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agent `16467b4` (latest) | 6 | 3.00 | 3.07 | 3.00 | 3.17 | 3.50 | 2.83 | 3.17 | 2.33 | 3.17 | 3.00 | 3.50 | 2.50 |
| Workflow (same 6 topics) | 6 | 3.50 | 3.60 | 3.50 | 3.50 | 4.50 | 3.50 | 3.00 | 3.00 | 4.00 | 4.00 | 4.33 | 3.67 |
| Agent older (`pr06` + `pr05b`) | 4 | 2.35 | 2.35 | 2.33 | 2.75 | 3.00 | 2.50 | 2.25 | 1.25 | 2.50 | 2.25 | 2.75 | 1.75 |
| Agent `6bb459f` only | 3 | 2.20 | 2.20 | 2.33 | 2.67 | 2.67 | 2.33 | 2.33 | 1.00 | 2.33 | 2.33 | 2.67 | 1.67 |
| Workflow (same 4 older topics) | 4 | 3.25 | 3.30 | 3.42 | 3.50 | 3.25 | 3.50 | 3.25 | 2.75 | 3.75 | 3.50 | 4.00 | 3.75 |
| Agent all | 10 | 2.74 | 2.78 | 2.73 | 3.00 | 3.30 | 2.70 | 2.80 | 1.90 | 2.90 | 2.70 | 3.20 | 2.20 |
| Workflow all | 10 | 3.40 | 3.48 | 3.47 | 3.50 | 4.00 | 3.50 | 3.10 | 2.90 | 3.90 | 3.80 | 4.20 | 3.70 |

### Per-video scores

| Topic | Engine | Commit | Label | Scenes | TEB5 | TEB_j | EduVis | Layout | Accuracy | Clarity | Progression | Polish | Depth | Scaffolding | Curriculum | Math |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_linear_slope` | agent | `16467b4` | K | 2/3 | 3.80 | 3.60 | 3.33 | 4 | 5 | 4 | 3 | 3 | 3 | 3 | 4 | 4 |
| `01_linear_slope` | workflow | baseline | O | 3/3 | 2.00 | 2.20 | 1.67 | 1 | 5 | 2 | 1 | 1 | 3 | 2 | 4 | 4 |
| `02_quadratic_vertex` | agent | `6bb459f` | L | 3/3 | 2.80 | 2.80 | 3.00 | 3 | 4 | 3 | 3 | 1 | 3 | 3 | 4 | 2 |
| `02_quadratic_vertex` | workflow | baseline | S | 3/3 | 4.40 | 4.40 | 4.00 | 5 | 5 | 4 | 4 | 4 | 4 | 4 | 5 | 4 |
| `03_derivative_tangent` | agent | `16467b4` | H | 3/3 | 3.20 | 3.20 | 3.33 | 4 | 3 | 3 | 4 | 2 | 3 | 3 | 3 | 1 |
| `03_derivative_tangent` | workflow | baseline | D | 3/3 | 4.20 | 4.20 | 4.67 | 4 | 4 | 4 | 5 | 4 | 4 | 5 | 4 | 4 |
| `04_ohms_law` | agent | `16467b4` | C | 3/3 | 2.60 | 3.00 | 2.67 | 2 | 4 | 2 | 3 | 2 | 4 | 3 | 4 | 3 |
| `04_ohms_law` | workflow | baseline | F | 3/3 | 3.80 | 3.60 | 3.67 | 4 | 5 | 4 | 3 | 3 | 3 | 4 | 4 | 4 |
| `05_velocity_time` | agent | `16467b4` | G | 3/3 | 2.80 | 3.20 | 2.67 | 3 | 4 | 2 | 3 | 2 | 4 | 3 | 4 | 1 |
| `05_velocity_time` | workflow | baseline | N | 3/3 | 3.80 | 4.00 | 4.00 | 4 | 4 | 4 | 3 | 4 | 5 | 5 | 5 | 5 |
| `06_hookes_law` | agent | `6bb459f` | R | 2/3 | 2.20 | 2.20 | 2.00 | 3 | 3 | 2 | 2 | 1 | 2 | 2 | 2 | 1 |
| `06_hookes_law` | workflow | baseline | Q | 3/3 | 2.80 | 3.00 | 3.00 | 3 | 3 | 3 | 3 | 2 | 4 | 3 | 4 | 3 |
| `07_boyles_law` | agent | `7deb32b` | P | 3/3 | 2.80 | 2.80 | 2.33 | 3 | 4 | 3 | 2 | 2 | 3 | 2 | 3 | 2 |
| `07_boyles_law` | workflow | baseline | A | 3/3 | 3.20 | 3.20 | 3.67 | 3 | 3 | 4 | 3 | 3 | 4 | 4 | 4 | 5 |
| `08_ph_scale` | agent | `16467b4` | T | 3/3 | 2.20 | 2.20 | 2.00 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 3 | 1 |
| `08_ph_scale` | workflow | baseline | E | 3/3 | 3.80 | 3.80 | 3.67 | 4 | 5 | 4 | 3 | 3 | 4 | 4 | 4 | 3 |
| `09_population_growth` | agent | `16467b4` | J | 3/3 | 3.40 | 3.20 | 4.00 | 4 | 2 | 4 | 4 | 3 | 3 | 4 | 3 | 5 |
| `09_population_growth` | workflow | baseline | B | 3/3 | 3.40 | 3.80 | 3.33 | 4 | 4 | 3 | 3 | 3 | 5 | 4 | 5 | 2 |
| `10_enzyme_activation` | agent | `6bb459f` | M | 3/3 | 1.60 | 1.60 | 2.00 | 2 | 1 | 2 | 2 | 1 | 2 | 2 | 2 | 2 |
| `10_enzyme_activation` | workflow | baseline | I | 3/3 | 2.60 | 2.60 | 3.00 | 3 | 2 | 3 | 3 | 2 | 3 | 3 | 3 | 3 |

### Head-to-head deltas

Values show `agent - workflow` on each paired topic.

| Topic | Agent commit | dTEB5 | dEduVis | dMath | Winner (TEB5) |
| --- | --- | ---: | ---: | ---: | --- |
| `01_linear_slope` | `16467b4` | +1.80 | +1.66 | 0 | agent |
| `02_quadratic_vertex` | `6bb459f` | -1.60 | -1.00 | -2 | workflow |
| `03_derivative_tangent` | `16467b4` | -1.00 | -1.34 | -3 | workflow |
| `04_ohms_law` | `16467b4` | -1.20 | -1.00 | -1 | workflow |
| `05_velocity_time` | `16467b4` | -1.00 | -1.33 | -4 | workflow |
| `06_hookes_law` | `6bb459f` | -0.60 | -1.00 | -2 | workflow |
| `07_boyles_law` | `7deb32b` | -0.40 | -1.34 | -3 | workflow |
| `08_ph_scale` | `16467b4` | -1.60 | -1.67 | -2 | workflow |
| `09_population_growth` | `16467b4` | 0.00 | +0.67 | +3 | tie |
| `10_enzyme_activation` | `6bb459f` | -1.00 | -1.00 | -1 | workflow |

### Recorded defects on the six `16467b4` agent videos

- `01_linear_slope` (label `K`) missed Scene 3 (`max_steps=16` across retries), omitted rise/run step triangles, crowded `(2, 5)` over `y = 2x + 1`, and used ASCII `->` in a caption.
- `03_derivative_tangent` (label `H`) leaked raw LaTeX tokens `quad`, `implies`, and `quadf'(1) = 2` in the Scene 3 equation box, wrote `x² - 1/x - 1` without parentheses, and omitted the secant line in Scene 1.
- `04_ohms_law` (label `C`) overlapped the Scene 3 bottom formula box onto the lower borders of `Circuit A` and `Circuit B`, stripped spaces in `Ohm'sLaw` and `0.25A/V`, drew a flat line for the resistor, and clipped dot `(24 V, 6 A)` above tick `5`.
- `05_velocity_time` (label `G`) printed raw `\Δv / \Δt` with stray backslashes in Scene 2, shrunk the Scene 1 graph with raw `v_0=2`, stacked `16 m` and `8 m` above the shaded area without a divider line, and stripped spaces before units (`24m`, `2m/s`).
- `08_ph_scale` (label `T`) stripped all spaces inside math mode (`Negativelogarithmbase10ofhydroniumconcentration`), left literal `K_w` in titles and box headers, shrunk the `Weak Acid (CH3COOH)` card text, omitted numeric pH ticks, and showed no base examples in Scene 3.
- `09_population_growth` (label `J`) inverted Scene 3 by plotting `Logistic S-curve (K=1000)` (~800 at `t = 30`) far above `Exponential J-curve` (~200 at `t = 30`), omitted a dashed `K = 1000` asymptote line, and left an unlabeled orange dot near `(35, 950)` in Scene 2.

On the older four agent videos (`L`, `R`, `P`, `M`), the judge re-confirmed `[SCENE_TASK]` placeholder tags (`02`, `10`), raw LaTeX tokens (`F_{app}`, `\Work`, `40\ N`, `PE_el` on `06`), equation switching (`02`), missing Scene 1 (`06`), inconsistent `scene_01` badges (`07`), and mislabeled `ΔG` with floating `Products` dots (`10`).

## Execution telemetry

The six `16467b4` videos ran in two sequential batches (`max_concurrency=1`, `max_wall_seconds=1800.0`, `use_rag=True`, `enable_tts=True`) against isolated `control-kindus --seed clone` databases (`agent_3new` and `agent_3last`). Total run time was `6041.3s` (`100m 41s`, mean `1006.9s` per topic). The development `kindus` database stayed untouched at `9,681` rows in `curriculum_chunks`, `25` rows in `jobs`, and zero `agent_*` tables before and after both batches.

| Topic | Batch | Wall time in s | Status | Scenes passed | PRISM | Max freeze in s | RAG queries | KV cache hit ratio | Compactions | Reflexions | Tool calls |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `03_derivative_tangent` | `agent_3new` | 989.60 | `completed` | 3 of 3 | 0 | 0.266 | 2 | 0.0000 | 5 | 7 | 6 |
| `04_ohms_law` | `agent_3new` | 1122.60 | `completed` | 3 of 3 | 0 | 0.200 | 2 | 0.0000 | 10 | 18 | 6 |
| `08_ph_scale` | `agent_3new` | 1181.21 | `completed` | 3 of 3 | 0 | 0.200 | 4 | 0.2504 | 8 | 12 | 9 |
| `01_linear_slope` | `agent_3last` | 1711.61 | `partial_success` | 2 of 3 | 0 | 0.200 | 2 | 0.0000 | 8 | 9 | 10 |
| `05_velocity_time` | `agent_3last` | 684.16 | `completed` | 3 of 3 | 0 | 0.267 | 1 | 0.5139 | 6 | 17 | 9 |
| `09_population_growth` | `agent_3last` | 352.13 | `completed` | 3 of 3 | 0 | 0.267 | 3 | 0.3442 | 1 | 3 | 9 |

One telemetry bug appeared on `01_linear_slope`. Its `scene_durations` array reported `[19.2, 19.8, 11.2]` (`50.2s`), while the stitched `01_linear_slope_16467b4.mp4` file contains only Scenes 1 and 2 (`39.11s`).

The four earlier agent runs kept on disk used `max_wall_seconds=900.0`. At `6bb459f`, `02_quadratic_vertex` ran `1081.01s` (`budget_exceeded` with `3` of `3` muxed scenes), `06_hookes_law` ran `961.10s` (`completed` with `2` of `3` scenes), and `10_enzyme_activation` ran `976.27s` (`budget_exceeded` with `3` of `3` scenes). At `7deb32b`, `07_boyles_law` completed `3` of `3` scenes with `0.200s` max freeze.

## Limiter and defect priorities

Math rendering is the largest measured gap between `16467b4` agent videos and the workflow baseline (`2.50` versus `3.67`, `-1.17`). Three concrete fixes address the defects repeated across the blind judge report:

1. Reject or sanitize bare LaTeX control words (`\quad`, `quad`, `\implies`, `implies`, `\Δ`, `\Work`, `40\ N`), raw underscores in titles and headers (`K_w`, `P_1`, `v_0`), and multi-word prose passed into `MathTex` (space stripping).
2. Add a layout check in `layout_guard.py` for formula boxes overlapping adjacent card borders (`04_ohms_law` Scene 3) and exclude failed scenes from `scene_durations` (`01_linear_slope`).
3. Regenerate `02_quadratic_vertex`, `06_hookes_law`, `07_boyles_law`, and `10_enzyme_activation` on current `main` after those fixes land, then rerun the single-pass blind evaluation with a second-vendor judge if available.

## Regeneration commands

Run these commands from `/home/faran/AI Projects/Kindus` to reproduce an isolated agent video batch without mutating the development `kindus` database.

1. Launch an isolated stack seeded from the development database:

```bash
./.agents/skills/verify/scripts/control-kindus launch --run-id agent_eval --seed clone
./.agents/skills/verify/scripts/control-kindus doctor --run-id agent_eval
```

2. Run the sequential `paired_eval` agent benchmark using `db_url` from `/tmp/kindus-verify-agent_eval/state.json` (for the four topics registered in `PAIRED_EVAL_TOPICS`):

```bash
DATABASE_URL="<db_url_from_state_json>" .venv/bin/python -u benchmark.py \
	--suite paired_eval \
	--engine agent \
	--topics 02_quadratic_vertex,06_hookes_law,07_boyles_law,10_enzyme_activation \
	--max-concurrency 1 \
	--output-dir /tmp/kindus-verify-evidence/agent_eval/agent \
	--save-videos-dir output/agent_videos \
	--video-suffix _main \
	--no-write-markdown
```

3. Verify stream metadata and tear down the isolated database:

```bash
for f in output/agent_videos/*.mp4; do
	ffprobe -v error -show_entries format=duration,size:stream=codec_name,width,height,r_frame_rate,sample_rate,channels -of compact "$f"
done
./.agents/skills/verify/scripts/control-kindus cleanup --run-id agent_eval
```
