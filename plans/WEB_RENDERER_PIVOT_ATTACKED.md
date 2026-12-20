  Do not execute WEB_RENDERER_PIVOT_PLAN.md as written. Direct checks against this host, the codebase, and v3 telemetry refute six premises baked into the plan.

  Your goal is to stress-test WEB_RENDERER_PIVOT_PLAN.md before spending engineering effort on a flawed pivot. No files changed in this critique.
  The overarching premise the plan repeats. Like versions 1 through 4 before it, WEB_RENDERER_PIVOT_PLAN.md assumes building a large custom rendering engine, custom helper DSL, and
  automated bounding-box guard around the same Stage A prose to Stage B code handoff will fix video quality before isolating which variable actually drives the failures.

  1. PR-01's RAG fix proposes two rules that already exist in code. PR-01 says to cap format_curriculum_context to 3 chunks and tell Stage A to stay within 3 to 4 visual elements.
  Measured in main.py:82, db.py:324, and agent.py:130, Kindus already retrieves top_k = 3 and already tells Stage A to default to 3 scenes and 4 labeled visual elements. Even with both
  rules live, v3 RAG-ON still generated 4-scene lessons on main_02, main_04, main_05, main_08, and main_09 and scored -0.25 on Element Layout. Repeating the same cap does nothing because
  the real problem is injecting roughly 1,200 tokens of raw textbook paragraphs straight into plan_lesson without separating spoken narration facts from on-screen visual objects.

  2. PR-05's bakeoff is confounded and sits behind three PRs of sunk cost. The plan asks you to build PR-02, PR-03, and PR-04 (thousands of lines of Playwright sharding, validators, DOM
  guards, and plot compilers) before running a single head-to-head video comparison in PR-05. Worse, PR-05 rigs the comparison. renderer_backend="web" gets escalated Stage B models,
  parametric curves, multi-branch plotting, PointOnCurve, horizontal bands, leader lines, and composable panels, while renderer_backend="manim" gets only PR-01 and stays stuck on gemini-
  3.5-flash-lite and the old AxesPlotSpec. Changing model tier, plot schema, and renderer at the same time makes it impossible to know whether HTML and CSS won or whether a stronger coder
  and better plot spec won.

  3. PR-04's Stage B escalation math breaks PR-06's 180-second latency gate. Measured in BENCHMARK_REPORT.md:70-76, gemini-3.8-flash took 108.41s for one call (1 of 2 ok) and gemini-
  helium took 25.24s median (38.09s max). PR-04 lists gemini-3.8-flash ahead of gemini-helium even though gemini-3.8-flash is 4.3x slower and failed half its v3 calls. Running 4 scenes of
  raw generation plus repair on gemini-helium or gemini-3.8-flash burns 120s to 300s+ in LLM wait time alone before Chromium rendering or TTS, breaking PR-06's 180-second limit and
  turning PR-05's 38-video batch (~130+ scenes) into a multi-hour quota risk.

  4. PR-03's Chromium memory budget overcommits this host and sneaks back a JS build chain. Measured via free -h, nproc, and /home/faran/.local/bin/chromium --version, this host has 15
  GiB total RAM (10 GiB available right now), 12 CPU cores, and runs full Google Chrome for Testing 156.0.8078.4 via /usr/local/bin/chrome-launcher, not Chrome Headless Shell. Allowing
  2.5 GB RSS across 4 worker tabs hits 10 GB for one lesson before Postgres, fastembed, Kokoro ONNX, FastAPI, or a second concurrent request. PR-03 also claims zero build step while
  requiring npm TypeScript ESM packages (@remotion/paths and @remotion/layout-utils) bundled into web_renderer/assets/, and fitText measures plain canvas text rather than rendered KaTeX
  math trees.

  5. PR-03's dom_guard.py repeats the exact AABB blind spot that broke Manim's layout_guard.py. Inside <svg>, getBoundingClientRect() returns an axis-aligned bounding box. A diagonal
  double-slit ray or curved torque arrow produces a giant rectangle spanning the diagram, so sibling overlap checks either reject clean labels inside plots or force you to exclude <svg>
  paths and go blind to Bucket B (46.5% of visible defects). scrollWidth > clientWidth also reports zero overflow for SVG shapes clipped by a viewBox.

  6. PR-03's window.renderFrame(frame, fps) ban discards LLMs' best web training data and recreates custom-API crashes. Seven of 21 v3 crashes came from flash-lite guessing keyword
  arguments on Kindus's custom manim_layout.py helpers. Banning CSS @keyframes and forcing LLMs to write procedural window.renderFrame(frame, fps) math against custom runtime.js helpers
  creates another unfamiliar DSL and invites JS runtime and NaN blank-frame bugs, when paused Web Animations API (element.getAnimations() with .pause() and .currentTime = tMs) or GSAP
  .seek(t) gives deterministic frame stepping on standard syntax LLMs already know. PR-05 also bundles three separate projects (EduVisBench and TEB loaders, a TeachQuiz VLM-unlearning
  pipeline, and a 38-video bakeoff) into one PR, while the entire plan preserves the Stage A prose to Stage B code telephone game that produced 4.0 m versus (2 m) contradictions on
  main_09.

  What to do instead before writing any pivot engine. First, land only the proven bug fixes (visual_qa.py steady sampling, VQA 503 separation, _compute_rank, benchmark.py EduVis
  reporting, and a structured OpenStax fact extractor that feeds concise formulas and terms instead of 1,200 tokens of raw prose). Second, run a throwaway 1-day prototype on 3 hard topics
  (Double-slit, Titration, and Torque) holding the Stage B model identical across both renderers (gemini-helium versus flash-lite tested explicitly, not 108s 3.8-flash), using a tiny
  single-script 1-tab Playwright plus HTML, KaTeX, SVG, and paused WAAPI or GSAP runner with zero SceneRenderer refactor, zero plot compiler, and zero npm packages. Only write a full
  multi-PR migration plan after those 3 controlled pairs prove on real MP4s and real host RAM that the web stack beats Manim when the model tier is held constant.

  Principles that shaped this attack. Attack the Premise drove writing down the plan's shared premise and exposing six hidden assumptions before starting PR-01. Prove It Works pushed
  testing top_k, STORYBOARD_SYSTEM_PROMPT, host RAM, /home/faran/.local/bin/chromium, and v3 model latencies directly instead of trusting the plan we just wrote. Explain the Number caught
  the confounded three-variable bakeoff in PR-05 and showed how 108.41s gemini-3.8-flash calls and 4 x 2.5 GB Chromium workers break the plan's own perf gates.
