  Do not execute plans/WEB_RENDERER_PIVOT_PLAN.md as written. Live tests against v4 telemetry, video_stitcher.py, /usr/bin/ffmpeg, and /home/faran/.local/bin/chromium refute its core
  premise and expose six concrete defects.

  Your goal was to stress-test the updated plans/WEB_RENDERER_PIVOT_PLAN.md with Attack the Premise and check what carries over from plans/WEB_RENDERER_PIVOT_ATTACKED.md. No files changed
  during this audit (measured by git status -sb).

  Four principles shaped this attack:

  • Guard the Context Window split the audit across two parallel read-only subagents (one for v4 data and codebase architecture, one for live Chromium, WAAPI, and FFmpeg probes) so raw
  JSON and CDP traces stayed out of this thread.
  • Attack the Premise forced writing down the plan's core premise and checking how v4's 31 scenes actually distributed across planner tiers and archetypes instead of assuming Manim
  caused non-axes failures.
  • Explain the Number exposed PR-00's N=2 non-axes sample size against a 2.0-point single-topic noise floor, the 44% blind spot rigging PR-04's 60% violation gate, the 5x RSS undercount
  from /usr/bin/time -v, and Stage A's 88s to 296s latency breaking the 180s budget.
  • Prove It Works ran real mixed-FPS FFmpeg concatenation, real Chromium CDP 240-frame capture, real WAAPI and getBBox() tests, and /proc/<pid>/status RSS sums on this host instead of
  trusting the plan's text.

  The core premise of plans/WEB_RENDERER_PIVOT_PLAN.md is that Manim cannot render non-axes layouts cleanly, so moving freehand non-axes codegen to HTML, CSS Grid, KaTeX, and SVG will fix
  the benchmark. Direct inspection of all 31 v4 scenes across .git/pstack/resume/d14195d6-57c4-4828-aa9f-2463aa5d3349/h4_part2_results.json,
  .git/pstack/resume/d14195d6-57c4-4828-aa9f-2463aa5d3349/all10_combined.json, and BENCHMARK_REPORT.md contradicts that premise:

  • Non-axes Manim passed 100% under gemini-helium. Topic #1 Factoring (Scene 1 geometric_diagram, Scene 2 process_flow) and Topic #2 Sinusoidal (Scene 4 two_panel_comparison) ran 3 of 3
  non-axes scenes with 0 PRISM violations, 3 of 3 Zero-Fallback, 3 of 3 VQA, and Element Layout scores of 5 and 4, beating v3 (measured).
  • Failure happened strictly after 503 cooldowns downgraded planning and repair. All 25 PRISM violations occurred on the 13 non-axes scenes planned by gemini-3.8-flash (#4, #5, #9) or
  gemini-3.5-flash-lite (#7, #10) while Attempt-3 gemini-helium repair escalation was also cooled down, with 20 of 25 (80%) concentrated in just #4 Double-slit (10) and #5 DNA (10)
  (measured). Even deterministic axes_plot topic #6 dropped from Layout 5 under v3 gemini-helium to Layout 3 under v4 flash-lite.
  • Low-PRISM failures prove freehand SVG will not fix spatial semantics. Topic #7 Ellipse (1 PRISM) and Topic #9 Torque (1 PRISM, 3 of 3 VQA) had almost zero layout collisions yet still
  scored Layout 2 because flash-lite placed arrows in empty space, detached a dashed line, and drew 3 m and 2 m lever arms at equal length (measured). axes_plot hit 86.7% Pass@1 and 0
  PRISM in Manim because scene_compiler.py replaced freehand codegen with a typed JSON spec and deterministic compiler, whereas the pivot plan preserves Stage A prose (visual_instructions
  in schemas.py:25) feeding freehand Stage B HTML and SVG codegen.

  Six concrete runtime and methodological flaws also break the updated plan as written:

  1. Hybrid stitching silently corrupts A/V sync in video_stitcher.py:127-146. PR-01 adds fps=24 to mux_scene_audio while leaving Manim at 15 fps and never updates stitch_videos, which
  uses raw -f concat with no frame-rate normalization. Running stitch_videos's exact FFmpeg command on two 5.000s H.264 and AAC clips (15 fps tb=1/15360 and 24 fps tb=1/12288) exited 0
  and passed probe_mp4, yet dropped 74 frames in 15 then 24 order (8.067s video versus 10.077s audio, -2.01s desync) and stretched 24 then 15 order to 12.417s (+2.34s desync with a 1.292s
  frozen transition gap) (measured). Four of ten benchmark topics (#1, #2, #7, and #10) mix axes_plot and non-axes scenes, and hybrid mode still retains 3,567 lines of Manim code while
  splicing Cairo Pango visuals next to Chromium KaTeX visuals inside one video.
  2. PR-04's 60% violation-drop gate is rigged by a 44% blind spot. PR-02 excludes <svg><path> and <line> strokes from dom_guard.py, yet 11 of 25 (44%) of v4 PRISM defects are
  shape_overlap between text and curves, lines, or borders (measured). PR-04 then grades violation reduction using dom_overflow_count, svg_text_overlap_count, katex_error_count, and
  blank_frame_count, none of which measure shape_overlap.
  3. WAAPI stepping and dom_guard.py fail on standard browser behavior. Live CDP probes in this host's Chromium proved five failures (measured): default animation-fill-mode: none
  animations vanish from document.getAnimations() after finishing or seeking past their end so rewinding from dom_guard hold checks to t=0 fails; animation-delay with fill: forwards
  flashes un-animated base styles before delay starts unless fill: both is enforced; SVG SMIL (<animate>, <animateTransform>) is ignored by document.getAnimations() and not banned in PR-
  02; getBBox() ignores both SVG and CSS transforms (text translated to (500, 300) outside viewBox="0 0 400 200" still reported {x: 10, y: 6} and passed clipping checks) and counts
  opacity: 0 text as collisions; and scrollWidth > clientWidth misses all negative left-edge clipping (left: -80px, translateX(-100px)).
  4. Chromium binary, GL flag, throughput, and RSS claims on this host are wrong. /home/faran/.local/bin/chromium points to /usr/local/bin/chrome-launcher, which already execs chrome-
  headless-shell with --no-sandbox (measured, refuting line 20 of the plan). --gl=swangle is not a valid Chromium flag and logs a SwiftShader deprecation error without --enable-unsafe-
  swiftshader. Summing /proc/<pid>/status across all 7 to 8 Chromium processes gives 509 MiB (480p, 1 tab) to 625 MiB (480p, 2 tabs), well under 1.5 GiB, but PR-00's /usr/bin/time -v
  check reported only 95.9 MiB (5x undercount). Raw Node CDP capture alone (before Playwright IPC, KaTeX load, or dom_guard) took 15.41s at 480p (1 tab), leaving only 4.6s under the 20s
  gate, while 720p (20.82s) and explicit SwiftShader flags (21.22s) already exceeded 20s (measured).
  5. PR-00 is underpowered and arm-asymmetric. Only #4 and #9 (both Physics) are non-axes while #8 Titration is 3 of 3 axes_plot, omitting the worst non-axes failures (#5 DNA with 10
  PRISM and #10 Neuron with 3 PRISM and Layout 1). PR-00 pits the full v4 Manim stack (validator, PRISM guard, 3-attempt ledger, Helium escalation, replan, VQA) against a bare 150-line
  web script, and gates on +1.0 Layout from n=1 trial even though #4 alone swung 2.0 Layout points (1 versus 3) across v3 runs in
  .git/pstack/resume/d14195d6-57c4-4828-aa9f-2463aa5d3349/v3_blind_scores_unblinded.json.
  6. The 180s latency gate and benchmark.py EduVis fix miss the real code. In v4, Stage A 503 fallback alone took 88s to 296s (7 of 10 videos took 183.6s to 457.5s), so swapping renderers
  cannot satisfy PR-03 or PR-05's 180s gate (measured). Also benchmark.py:644 already aggregates judge.py's three-term eduvis_overall; only BENCHMARK_REPORT.md averaged two terms.

  plans/WEB_RENDERER_PIVOT_ATTACKED.md remains directly useful because half of its six critiques survived the rewrite in new form. Points 1 (RAG caps) and 4 (npm build chain and RAM
  ceiling) are fixed. Point 2 (confounded bakeoff) moved earlier to PR-00 but stayed N=2 and arm-asymmetric. Point 3 (3.8-flash latency) left Stage B but still breaks the 180s budget in
  Stage A. Point 5 (SVG AABB blindness) turned into the 44% blind spot in PR-04's gate. Point 6 swapped renderFrame for WAAPI (which has fill: none and SMIL bugs) while leaving the Stage
  A prose to Stage B freehand codegen handoff intact.

  Before building any web renderer or running PR-00, test the actual competing hypotheses directly with zero new rendering stack:

  1. Run #4 Double-slit, #5 DNA, #9 Torque, and #10 Neuron on current v4 Manim (b51061e) once gemini-helium is healthy (or compare gemini-helium against flash-lite cleanly without hidden
  503 downgrades) to measure how much of the non-axes collapse is pure planner and repair tier degradation.
  2. Prototype one typed deterministic Manim compiler for process_flow (the archetype behind #5 DNA's 10 PRISM violations) to test whether typed specs plus deterministic compilation beat
  freehand codegen on non-axes scenes just as scene_compiler.py did for axes_plot.
  3. Only if healthy gemini-helium or typed Manim compilers still fail non-axes layouts, revise plans/WEB_RENDERER_PIVOT_PLAN.md to fix stitch_videos FPS normalization, test all 4 non-
  axes failure topics (#4, #5, #9, #10) with matched guard arms, ban SVG SMIL and require fill: both, measure multi-process RSS from /proc, and judge both renderers solely on identical
  blind visual rubrics.