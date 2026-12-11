# Phase 05. Visualizers, motion, and harness

## Goal

Build the reusable visualizer system, token-driven motion, and the frame-by-frame harness. The builder stops for owner approval at Gate 3.

## Read first

Read `docs/prompts/core/visualizers-motion-tokens-and-harness.md` (CORE-VIZ-01, CORE-MOTION-01, CORE-TOK-01, CORE-HARN-01 to CORE-HARN-03), `docs/prompts/ui-build-prompt-live.md` (LIVE-21, LIVE-22), and `docs/prompts/core/visual-direction-and-review-gates.md` (CORE-VIS-17). Read the Gate 2 decision recorded in the progress file. Do not start this phase until Gate 2 is approved.

## Regression step

Run `git status`. Then run every Phase 01 to Phase 04 check command recorded in the progress file, including `core-states` and the shell layout scenarios. The expected result is exit code 0 from each command. A failing result is any earlier failure, and the builder fixes it before building visualizers.

## Items

### P05-01. Build the Live visualizers from supplied mock data

Do this: Build waveform, log-frequency spectrum, scrolling spectrogram, peak and loudness meters, clipping, true peak, limiter, gain reduction, difference curve, reference, shadow, shadow result, IR time and frequency views, the EQ curve, and manifest-declared overlays from mock data with simultaneous input and output.
Implements: CORE-VIZ-01, LIVE-21.
Check: Run `npm run harness -- --scenario live-visualizers`. The expected result is `PASS live-visualizers` with input and output rendered together and every layer badged with provenance. A failing result is a fabricated sample, channel, spectrum, or match value, or an unbadged layer in the screenshot evidence.
Evidence: `docs/progress/evidence/phase-05/P05-01.md`.

### P05-02. Prove stale and disconnected states never look live

Do this: Mark stale data, and remove the live appearance on disconnect, device loss, and rendering failure, with a text alternative and data table export for every visualizer.
Implements: CORE-VIZ-01, LIVE-21, LIVE-22.
Check: Run `npm run harness -- --scenario visualizer-stale-disconnected`. The expected result is `PASS visualizer-stale-disconnected` with stale badges visible and no animated graph after disconnect. A failing result is a silently frozen live-looking graph, a missing stale badge, or a missing text alternative.
Evidence: `docs/progress/evidence/phase-05/P05-02.md`.

### P05-03. Enforce axis, unit, and geometry honesty

Do this: Label logarithmic frequency axes, define the dBFS reference and time window, use fixed appropriate units and actual channel configuration, and preserve numeric readouts and geometry within 1 px across themes.
Implements: LIVE-22, CORE-VIZ-01.
Check: Run `npm run harness -- --scenario visualizer-geometry-honesty`. The expected result is `PASS visualizer-geometry-honesty` with a maximum geometry difference of 1 px between themes on identical data. A failing result is invented stereo, a changed readout, or a difference over 1 px.
Evidence: `docs/progress/evidence/phase-05/P05-03.md`.

### P05-04. Implement token motion timings and control behaviour

Do this: Implement hover at 120-180 ms, press within one frame, release at 150-250 ms, state at 180-260 ms, layout at 220-320 ms, theme at 300-500 ms, entrance at 200-300 ms, exit at 150-250 ms, emphasis at 400-600 ms once, and capped ambient motion `[ASSUMPTION]`, with safety immediate.
Implements: CORE-MOTION-01.
Check: Run `npm run harness -- --scenario motion-timings`. The expected result is `PASS motion-timings` with each measured duration inside its range and press feedback within one frame. A failing result is a duration outside its range, repeated emphasis animation, or safety feedback delayed by animation.
Evidence: `docs/progress/evidence/phase-05/P05-04.md`.

### P05-05. Implement knob, slider, list, and reduced-motion behaviour

Do this: Support drag, precision entry, reset, tooltip, scroll, keyboard input, and schema steps on knobs and sliders, cancel drags with Escape and restore the prior value, animate lists without obscuring content, and preserve information under reduced motion.
Implements: CORE-MOTION-01, CORE-VIZ-01.
Check: Run `npm run harness -- --scenario motion-controls`. The expected result is `PASS motion-controls` with Escape restoring the prior value in the recorded event log. A failing result is a changed value after Escape, jittering tabular numerals, or lost information under reduced motion.
Evidence: `docs/progress/evidence/phase-05/P05-05.md`.

### P05-06. Build the frame-by-frame harness

Do this: Render each selected transition frame by frame at 30, 60, and 120 fps with deterministic seek, capture every frame, produce contact sheets at all rates, sample properties, compare expected easing, report maximum deviation, and detect overshoot, subpixel landing, flicker, banding, layout shift, token violations, contrast failures, and reduced-motion and low-power failures.
Implements: CORE-HARN-01.
Check: Run `npm run harness -- --scenario frame-harness-core`. The expected result is `PASS frame-harness-core` with contact sheets in `docs/harness/` for all three rates. A failing result is a missing rate, a missing contact sheet, or a reported deviation with no recorded maximum.
Evidence: `docs/progress/evidence/phase-05/P05-06.md`.

### P05-07. Run the original harness scenario set

Do this: Cover hover, press and release, panel transitions, invalid drop, Escape, interrupted drag, workspace and mode switch, theme and density, reference, Core transitions, authority, first run, notifications, 50 notifications/sec, xrun and bake storm, device loss and recovery, service detach and reattach, bake lifecycle, max telemetry, resize, reduced motion, low power, rendering failure, telemetry drops, and UI overload with a fixed mock workload.
Implements: CORE-HARN-02.
Check: Run `npm run harness -- --scenario-set original`. The expected result is `PASS original` for the set with one evidence line per scenario in `docs/harness/`. A failing result is any scenario without an evidence line or any scenario skipped without a BLOCKED record.
Evidence: `docs/progress/evidence/phase-05/P05-07.md`.

### P05-08. Prove renderer failure does not block Live in the harness

Do this: Inject rendering failure, telemetry drops, and UI overload under a fixed mock workload and prove that engine state, resource state, and job state honesty remain correct.
Implements: CORE-HARN-03, CORE-PROC-01.
Check: Run `npm run harness -- --scenario renderer-failure-live-honesty`. The expected result is `PASS renderer-failure-live-honesty` with Live mock state unchanged during each injected fault. A failing result is changed Live state, a live-looking frozen graph, or a missing honesty field in the report.
Evidence: `docs/progress/evidence/phase-05/P05-08.md`.

### P05-09. Capture the Gate 3 review package

Do this: Capture the visualizers in each selectable design, the contact sheets at 30, 60, and 120 fps, and recorded clips of hover, press, state, layout, and theme transitions.
Implements: CORE-VIS-17.
Check: Run `ls docs/design-reviews/gate-3`. The expected result is exit code 0 with named screenshots and clips for each listed item. A failing result is a missing design, a missing contact sheet, or clips with no recorded build identity.
Evidence: `docs/progress/evidence/phase-05/P05-09.md`.

## Artifacts

Produce the runnable visualizer build, the frame harness and contact sheets in `docs/harness/`, the Gate 3 package, and a build identity file at `docs/progress/evidence/phase-05/build-identity.md`.

## Owner review. Gate 3

The builder stops for owner approval at Gate 3. The owner reviews these exact artifacts in `docs/design-reviews/gate-3/`: one screenshot per selectable visualizer design, the 30 fps contact sheet, the 60 fps contact sheet, the 120 fps contact sheet, and the recorded transition clips, plus the maximum deviation report from `docs/progress/evidence/phase-05/P05-06.md`. The builder records what it sees in each artifact in the P05-09 evidence file. If the builder cannot view images, the evidence file says so and the owner gate carries the visual judgment.

## Stop block

First, update `docs/progress/ui-build-progress.md` with what was completed, what evidence exists, decisions made, open issues, anything BLOCKED, the Gate 3 status, and the exact first action after owner approval. Second, leave the working tree in a clean state that shows only intended changes, and say so. Third, print this message and then stop all work: "PHASE 5 COMPLETE. I will not continue until you run /compact and tell me to continue."
