# Phase 02. Framework spike and performance budgets

## Goal

Prove the framework choice with a representative spike measured against the initial core-app budgets. The spike uses mock telemetry only and makes no audio-engine or optional-module guarantee.

## Read first

Read `docs/prompts/core/mock-framework-and-performance.md` (CORE-PERF-01 to CORE-PERF-05, CORE-MOCK-01) and `docs/prompts/core/process-protocol-and-service.md` (CORE-PROTO-04, CORE-PROTO-05). Read the Phase 01 evidence files named in `docs/progress/ui-build-progress.md`.

## Regression step

Run `git status`. Then run every Phase 01 check command recorded in the progress file, including `npm test`, `npm run build`, and the Phase 01 harness scenarios. The expected result is exit code 0 from each command. A failing result is any Phase 01 check that now fails, and the builder fixes that failure before starting Phase 02 items.

## Items

### P02-01. Build the representative spike surface

Do this: Build two live spectra, a scrolling spectrogram, a waveform, 12 animated controls, docking, maximum-intended-rate mock telemetry, a stem mixer surface, a queue surface, a module manager surface, and Workbench shell surfaces in the spike.
Implements: CORE-PERF-03, CORE-PHASE-02.
Check: Run `npm run smoke`. The expected result is exit code 0 and a surface inventory that lists each spike element. A failing result is a missing element or a surface that needs a production backend to render.
Evidence: `docs/progress/evidence/phase-02/P02-01.md`.

### P02-02. Measure frame times at supported refresh rates

Do this: Measure p50, p95, and p99 frame time at 30 fps, 60 fps, and 120 fps when the display and renderer support each rate, and report unsupported rates without claiming them.
Implements: CORE-PERF-03, CORE-PERF-04.
Check: Run `npm run harness -- --scenario perf-frame-times`. The expected result is `PASS perf-frame-times` with p95 frame time under 8.3 ms at 120 Hz on reference-high hardware `[ASSUMPTION]`. A failing result is `FAIL perf-frame-times`, a missing rate, or a claimed rate that the display does not support.
Evidence: `docs/progress/evidence/phase-02/P02-02.md`.

### P02-03. Measure main-thread tasks, idle CPU, memory, and startup

Do this: Measure main-thread task duration, idle CPU, steady RSS, GPU memory, and cold start to interactive under the defined cache, duration, display, power, and scope conditions.
Implements: CORE-PERF-04.
Check: Run `npm run harness -- --scenario perf-core-budgets`. The expected result is `PASS perf-core-budgets` with no main-thread task over 4 ms, idle CPU under 2% of one core, cold start under 2.5 s to interactive, steady RSS under 600 MB, and GPU memory under 300 MB on reference-high hardware `[ASSUMPTION]`. A failing result is any value over its budget in the actual output or any missing measurement condition.
Evidence: `docs/progress/evidence/phase-02/P02-03.md`.

### P02-04. Measure clean build and packaged sizes

Do this: Measure clean build disk size, dependency installation size, and packaged base app size for the Live core without optional Workbench modules or models.
Implements: CORE-PERF-04, CORE-PERF-05.
Check: Run `npm run build` in a clean checkout state prepared by the harness. The expected result is a clean build under 2 GB and a packaged base app under 250 MB. A failing result is either size over budget or a packaged app that contains an optional Workbench module or model.
Evidence: `docs/progress/evidence/phase-02/P02-04.md`.

### P02-05. Test worker and GPU fallback paths

Do this: Test the OffscreenCanvas worker path, the GPU fallback path, and tray, service, and module worker lifecycle handling in the spike.
Implements: CORE-PERF-02, CORE-PERF-03.
Check: Run `npm run harness -- --scenario perf-fallback-paths`. The expected result is `PASS perf-fallback-paths` with each fallback producing the same numeric readouts within 1 px geometry. A failing result is a blank visualizer, changed numeric readouts, or a crash in the fallback path.
Evidence: `docs/progress/evidence/phase-02/P02-05.md`.

### P02-06. Validate reference-low and Pop!_OS targets

Do this: Run the frame, CPU, memory, and startup measurements on reference-low hardware `[ASSUMPTION]` and on Pop!_OS, and record CI targets Ubuntu 24.04, macOS 14, and Windows 11.
Implements: CORE-PERF-04.
Check: Run `npm run harness -- --scenario perf-reference-low`. The expected result is `PASS perf-reference-low` or a recorded Partial status with the exact missed budget named. A failing result is an unrecorded miss, a claimed Pop!_OS result without Pop!_OS output, or a budget silently changed in the report.
Evidence: `docs/progress/evidence/phase-02/P02-06.md`.

### P02-07. Record the framework decision

Do this: Record the Electron, TypeScript, and Vite decision, the Svelte 5 or Solid choice with justification, the rejected Tauri and Qt defaults, and the Flutter comparison condition in `docs/decisions/`.
Implements: CORE-PERF-01, CORE-PERF-02.
Check: Run `npm run smoke`. The expected result is exit code 0 and a decision file that names the chosen framework, the rejected defaults, and the condition that allows a Flutter comparison. A failing result is a missing decision file or a switch to Flutter without the required comparison record.
Evidence: `docs/progress/evidence/phase-02/P02-07.md`.

### P02-08. Prove offline jobs cannot consume the Live reservation in the spike

Do this: Run the spike queue surface at maximum mock load and prove that the resource reservation for Live remains intact.
Implements: CORE-PERF-05, MOD-41.
Check: Run `npm run harness -- --scenario perf-live-reservation`. The expected result is `PASS perf-live-reservation` with measured Live frame times inside budget while the queue runs. A failing result is a Live frame time over budget during queue load or a reservation value of zero in the output.
Evidence: `docs/progress/evidence/phase-02/P02-08.md`.

## Artifacts

Produce the measured spike, the performance evidence files, the framework decision record, a runnable spike build, and a build identity file at `docs/progress/evidence/phase-02/build-identity.md`.

## Owner review

No numbered review gate applies in this phase. The spike results go to the owner with the stop block message so the owner can accept the budgets or mark the phase Partial.

## Stop block

First, update `docs/progress/ui-build-progress.md` with what was completed, what evidence exists, decisions made, open issues, anything BLOCKED, and the exact first action of Phase 03. Second, leave the working tree in a clean state that shows only intended changes, and say so. Third, print this message and then stop all work: "PHASE 2 COMPLETE. I will not continue until you run /compact and tell me to continue."
