# Phase 07. Live processing surface

## Goal

Build the Live processing surface against the mock engine: references, the real-time chain view, Genesis, the Ursula slot, baking, A/B audition, tool and agent manifests, and the read-only Fabian memory panel. Live stays fully usable with no Workbench or optional modules installed.

## Read first

Read `docs/prompts/ui-build-prompt-live.md` (LIVE-01 to LIVE-22, LIVE-29 to LIVE-32), `docs/prompts/core/shell-layout-and-authority.md` (CORE-FAB-01 to CORE-FAB-03), and `docs/prompts/core/working-rules-and-scope.md` (CORE-SCOPE-02, CORE-SCOPE-05, CORE-SCOPE-08). Read the Gate 4 decision recorded in the progress file. Do not start this phase until Gate 4 is approved.

## Regression step

Run `git status`. Then run every Phase 01 to Phase 06 check command recorded in the progress file, including the docking and notification scenarios. The expected result is exit code 0 from each command. A failing result is any earlier failure, and the builder fixes it before building Live processing.

## Items

### P07-01. Show explicit capture, chain, output, and measured latency

Do this: Show microphone capture, the processing chain, and output as explicit simultaneous states with actual channel configuration, sample rate, buffer, and device format, and display measured latency with definition, source, limitations, freshness, and the under 20 ms target labelled as a target only.
Implements: LIVE-02, LIVE-03, LIVE-04.
Check: Run `npm run harness -- --scenario live-capture-and-latency`. The expected result is `PASS live-capture-and-latency` with input and output visible together and no target value presented as a measurement. A failing result is fabricated stereo from a mono fixture, a hidden capture state, or a target shown as achieved.
Evidence: `docs/progress/evidence/phase-07/P07-01.md`.

### P07-02. Keep the active chain until an engine-confirmed swap

Do this: Keep the current IR and active chain live during candidate evaluation, apply a candidate only on an engine-confirmed atomic swap, and leave the active chain untouched on failure, cancel, revert, or failed swap.
Implements: LIVE-05.
Check: Run `npm run harness -- --scenario live-swap-honesty`. The expected result is `PASS live-swap-honesty` with the active chain identifier unchanged in every failure case. A failing result is a swapped chain on a failed confirmation or a silent routing change in the log.
Evidence: `docs/progress/evidence/phase-07/P07-02.md`.

### P07-03. Build per-class recall, authority, and memory browsing

Do this: Classify mock input per class, recall saved fixes only when confidence, authority, and safety permit, keep classification, match, and per-parameter confidence separate, and provide the read-only Memory panel with classes, saved fixes, thresholds, authority, bake history, and IR versions.
Implements: LIVE-06, LIVE-07, LIVE-08, LIVE-09.
Check: Run `npm test -- live-fabian-recall`. The expected result is passing tests for permitted recall, blocked low-confidence Auto, and absent confidence shown as `unavailable`. A failing result is recall on absent confidence, an editable v1 memory panel, or session reset erasing memory in the fixture.
Evidence: `docs/progress/evidence/phase-07/P07-03.md`.

### P07-04. Build the Genesis panel with honest prediction states

Do this: Build the Genesis panel for audio-to-audio matching with `high`, `medium`, `low`, `not predicted`, `unavailable`, and `stale` states, separate provenance, backend-declared fields only, domain warnings, and inspectable failed, cancelled, reverted, previous, and result history, with no text prompt and no invented values.
Implements: LIVE-10, LIVE-11, LIVE-12.
Check: Run `npm run harness -- --scenario genesis-panel-honesty`. The expected result is `PASS genesis-panel-honesty` with missing fields shown as `unavailable` and no fabricated default value. A failing result is an invented range, unit, percentage, region control in production, or confidence shown as a reference match.
Evidence: `docs/progress/evidence/phase-07/P07-04.md`.

### P07-05. Reserve the paused Ursula slot and extensible tool slots

Do this: Reserve the Ursula slot with no current behaviour, render Ursula only from a declared backend contract if one appears in mock fixtures, and render other tools and agents through manifests with safe unknown states and no hardcoded cast.
Implements: LIVE-13, LIVE-14.
Check: Run `npm test -- ursula-slot`. The expected result is passing tests that prove the slot renders its paused state and that an unknown tool renders disabled with a reason. A failing result is silently active Ursula behaviour, a chat surface, or a hardcoded example treated as a commitment.
Evidence: `docs/progress/evidence/phase-07/P07-05.md`.

### P07-06. Build the bake queue with honest pending state

Do this: Build the bake queue with Queued, Running, Ready, Shadow Testing, Awaiting Approval, Applying, Active, Failed, Cancelled, and Reverted states, keep the current IR active during baking, show the pending reference chip and banner, clear pending state on confirmed result, failure, or cancel, and limit Live to max concurrent Live bakes 1 `[ASSUMPTION]`.
Implements: LIVE-15, LIVE-16.
Check: Run `npm run harness -- --scenario bake-pending-honesty`. The expected result is `PASS bake-pending-honesty` with `Active` shown only after mock engine swap confirmation. A failing result is an early `Active`, a second concurrent Live bake accepted, a cleared pending state without a result, or an invented ETA.
Evidence: `docs/progress/evidence/phase-07/P07-06.md`.

### P07-07. Implement the Live tool and agent manifest rendering

Do this: Render standard panels from the declared Live tool manifest fields and agent manifest fields, allow custom overrides, persist presets, permit `real-time` and `both` execution modes only when capability and resource checks pass, and fail unknown capabilities safely.
Implements: LIVE-17, LIVE-18, CORE-SCOPE-08.
Check: Run `npm test -- live-manifests`. The expected result is passing tests for one generated panel, one custom override, one unknown capability, and one blocked real-time claim. A failing result is a shell change needed to add the sample tool, an invented parameter range, or live availability implied by an offline tool.
Evidence: `docs/progress/evidence/phase-07/P07-07.md`.

### P07-08. Build A/B audition without UI DSP

Do this: Compare the active chain with a candidate, a retained previous version, or another backend-supported comparison, show the method and loudness status with `not loudness matched` when absent, support hold, restore, undo, and redo only when the engine reports them, and never let a comparison secretly leave a candidate active.
Implements: LIVE-19, LIVE-20.
Check: Run `npm run harness -- --scenario live-ab-audition`. The expected result is `PASS live-ab-audition` with the active chain identifier restored after every comparison. A failing result is a frontend crossfade in the code path, an invented match score, or a candidate left active after the scenario.
Evidence: `docs/progress/evidence/phase-07/P07-08.md`.

### P07-09. Build reference selection with pending and active clarity

Do this: Provide built-in and imported reference selection with stable IDs, license metadata, pending bake, active, previous, and match status, domain warnings, preserved originals, separate derived assets, and recovery for missing or corrupt references.
Implements: LIVE-29, LIVE-30.
Check: Run `npm test -- live-references`. The expected result is passing tests for import, pending selection, corrupt-reference recovery, and no silent replacement. A failing result is a replaced original, a missing license field, or a WAV-only restriction applied to a non-Live fixture.
Evidence: `docs/progress/evidence/phase-07/P07-09.md`.

### P07-10. Persist the Live session and prove renderer independence of policy

Do this: Persist chain, references, tools, presets, per-class memory, layout, panel state, autonomy, diagnostics, safe mode flag, output mute, theme, and shortcuts, restore the service snapshot and sequenced events on reconnect with stale commands rejected, and prove renderer failure cannot change engine policy in the mock contract.
Implements: LIVE-31, LIVE-32, CORE-PROC-07.
Check: Run `npm run harness -- --scenario live-session-renderer-failure`. The expected result is `PASS live-session-renderer-failure` with identical policy values before and after the injected renderer failure. A failing result is a changed policy value, a replayed stale command, or a session reset that erases memory.
Evidence: `docs/progress/evidence/phase-07/P07-10.md`.

### P07-11. Produce the Live demo build

Do this: Produce a runnable Live-only demo against the mock engine that covers capture state, reference selection, a bake, an A/B comparison, and the memory panel, with a build identity file.
Implements: CORE-DOC-02, LIVE-01.
Check: Run `npm run build` and `npm run smoke`. The expected result is exit code 0 from both commands with no Workbench module installed. A failing result is a demo that requires a download, a missing build identity field, or mock data presented as production.
Evidence: `docs/progress/evidence/phase-07/P07-11.md` and `docs/progress/evidence/phase-07/build-identity.md`.

## Artifacts

Produce the runnable Live demo build, the manifest and Genesis evidence, the bake and A/B harness evidence, and the build identity file. No Workbench build is required in this phase.

## Owner review

No numbered review gate applies in this phase. The owner receives the Live demo evidence with the stop block message. The builder records what it sees in the demo screenshots in the P07-11 evidence file. If the builder cannot view images, the evidence file says so.

## Stop block

First, update `docs/progress/ui-build-progress.md` with what was completed, what evidence exists, decisions made, open issues, anything BLOCKED, and the exact first action of Phase 08. Second, leave the working tree in a clean state that shows only intended changes, and say so. Third, print this message and then stop all work: "PHASE 7 COMPLETE. I will not continue until you run /compact and tell me to continue."
