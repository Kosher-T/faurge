# Phase 04. Core and shell

## Goal

Build the Core and the shared shell with the Live default layout, the mode switch, the top bar, and the dock regions. The builder stops for owner approval at Gate 2.

## Read first

Read `docs/prompts/core/visual-direction-and-review-gates.md` (CORE-VIS-19), `docs/prompts/core/shell-layout-and-authority.md` (CORE-SHELL-01 to CORE-SHELL-05, CORE-SHELL-08), `docs/prompts/core/working-rules-and-scope.md` (CORE-SCOPE-02 to CORE-SCOPE-04), `docs/prompts/ui-build-prompt-live.md` (LIVE-31), and the Gate 1 decision in `docs/design-direction.md`. Do not start this phase until the Gate 1 owner decision is recorded.

## Regression step

Run `git status`. Then run every Phase 01 to Phase 03 check command recorded in the progress file, including the token tests and the performance harness. The expected result is exit code 0 from each command. A failing result is any earlier failure, and the builder fixes it before building the shell.

## Items

### P04-01. Build the Core states from mock data

Do this: Build the nondockable Core with Listening, Analyzing, Shadow Testing, Applying, Recalling, Matched, Struggling, Manual, Fault, and Offline states driven only by mock engine evidence.
Implements: CORE-VIS-19.
Check: Run `npm run harness -- --scenario core-states`. The expected result is `PASS core-states` with each state rendered from its mock fixture. A failing result is a state inferred from Genesis confidence, a missing state, or `Matched` shown without backend evidence.
Evidence: `docs/progress/evidence/phase-04/P04-01.md`.

### P04-02. Prove the Matched honesty rule

Do this: Show `Matched` only with documented engine reference-similarity verification and backend `Matched` evidence, and show `match not measured` in every other case.
Implements: CORE-VIS-19, LIVE-12.
Check: Run `npm test -- core-matched-honesty`. The expected result is passing tests for the evidenced case and for the unevidenced case. A failing result is `Matched` in the unevidenced fixture output or confidence displayed as match.
Evidence: `docs/progress/evidence/phase-04/P04-02.md`.

### P04-03. Build the mode switch and Workbench name key

Do this: Build the persistent top-bar mode switch for Live and `WORKBENCH_MODE_NAME`, currently `Workbench` `[ASSUMPTION]`, with `Cmd/Ctrl+1` and `Cmd/Ctrl+2` `[ASSUMPTION]`, without resetting panels on switch.
Implements: CORE-SHELL-02, CORE-SCOPE-03, CORE-PLAT-04, WORK-01, WORK-32.
Check: Run `npm run harness -- --scenario mode-switch-shell`. The expected result is `PASS mode-switch-shell` with panel state preserved across both switches. A failing result is a reset panel, a hardcoded second-mode name in a second location, or a renamed internal key.
Evidence: `docs/progress/evidence/phase-04/P04-03.md`.

### P04-04. Build the top bar and dock regions

Do this: Build the top bar with Core, mode, autonomy, notifications, resource view, health, palette, Fabian pause, safety controls, and Global Panic, plus the left, centre, right, and bottom dock regions with Live additions.
Implements: CORE-SHELL-03, CORE-SHELL-04, LIVE-31.
Check: Run `npm run harness -- --scenario shell-live-layout`. The expected result is `PASS shell-live-layout` at 1280x720 with every listed element present once. A failing result is a missing safety control, a duplicated Core, or a dock region that cannot collapse secondary content first.
Evidence: `docs/progress/evidence/phase-04/P04-04.md`.

### P04-05. Build the fresh-install Workbench empty state

Do this: Show the designed Workbench empty state on a fresh Live-only install with Module Manager access, verified local import, offline install, and return to Live, and make no Workbench area a dead end.
Implements: CORE-SHELL-05, WORK-32.
Check: Run `npm run harness -- --scenario fresh-install-empty-workbench`. The expected result is `PASS fresh-install-empty-workbench` with the Live chain and references intact after entering and leaving the empty state. A failing result is a dead-end panel, a required download prompt, or a removed Live reference.
Evidence: `docs/progress/evidence/phase-04/P04-05.md`.

### P04-06. Keep Live safety visible in both modes

Do this: Keep mini Live status, one-step return, and safety controls visible in Workbench when a compact layout cannot show all Live panels, and never hide the Core behind module UI.
Implements: CORE-SHELL-02, CORE-SHELL-08, CORE-VIS-19.
Check: Run `npm run harness -- --scenario shell-compact-safety`. The expected result is `PASS shell-compact-safety` at the compact breakpoint with capture state and Global Panic reachable. A failing result is a hidden Core, a hidden capture indicator, or an unreachable safety control.
Evidence: `docs/progress/evidence/phase-04/P04-06.md`.

### P04-07. Capture the Gate 2 review package

Do this: Capture the shell at 1280x720, at compact size, at 4K scale, in both modes, and in every Core state reachable from the mock, with changed files, tests, and known issues listed.
Implements: CORE-VIS-17.
Check: Run `ls docs/design-reviews/gate-2`. The expected result is exit code 0 with named screenshots for each listed view. A failing result is a missing view, a missing known-issues list, or screenshots from an unrecorded build.
Evidence: `docs/progress/evidence/phase-04/P04-07.md`.

## Artifacts

Produce the runnable shell build with the Core, mode switch, top bar, docks, and empty state, the Gate 2 screenshots, and a build identity file at `docs/progress/evidence/phase-04/build-identity.md`.

## Owner review. Gate 2

The builder stops for owner approval at Gate 2. The owner reviews these exact artifacts in `docs/design-reviews/gate-2/`: the 1280x720 Live shell screenshot, the compact shell screenshot, the 4K-scale screenshot, the Workbench screenshot, and one screenshot per Core state, plus the changed-files and known-issues list from `docs/progress/evidence/phase-04/P04-07.md`. The builder records what it sees in each screenshot in the P04-07 evidence file. If the builder cannot view images, the evidence file says so and the owner gate carries the visual judgment. The builder compares the current build to the Gate 1 selected direction in the evidence file.

## Stop block

First, update `docs/progress/ui-build-progress.md` with what was completed, what evidence exists, decisions made, open issues, anything BLOCKED, the Gate 2 status, and the exact first action after owner approval. Second, leave the working tree in a clean state that shows only intended changes, and say so. Third, print this message and then stop all work: "PHASE 4 COMPLETE. I will not continue until you run /compact and tell me to continue."
