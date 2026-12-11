# Phase 10. Workbench designed surface

## Goal

Build the Workbench surface to the depth the prompts require now: designed seams, the minimal viable mock-proven surface, N-stem separation and mixing against mock data, spatial and format seams, and export. Production modules, models, and full pseudo-DAW features remain later work. Live acceptance never depends on this phase.

## Read first

Read `docs/prompts/ui-build-prompt-workbench.md` (WORK-01 to WORK-32), `docs/prompts/core/shell-layout-and-authority.md` (CORE-SHELL-05), `docs/prompts/ui-build-prompt-modules-jobs.md` (MOD-44 to MOD-52 for job seams used by Workbench), and `docs/prompts/core/visual-direction-and-review-gates.md` (CORE-VIS-17). Read the Phase 09 evidence named in the progress file.

## Regression step

Run `git status`. Then run every Phase 01 to Phase 09 check command recorded in the progress file, including the Live-only demo smoke test with no Workbench installed. The expected result is exit code 0 from each command. A failing result is any earlier failure, and the builder fixes it before Workbench work.

## Items

### P10-01. Build the project and file library with preserved originals

Do this: Build import, per-file state, project versioning, file recovery, source metadata for format, channels, sample rate, and length, simple search and grouping, and strict separation of originals, derived assets, rendered outputs, stems, and caches.
Implements: WORK-02, WORK-04, WORK-05, CORE-PHASE-03.
Check: Run `npm test -- workbench-library`. The expected result is passing tests that prove an imported original is byte-identical after processing, undo, and a failed render. A failing result is any modified original or derived output written into the original path.
Evidence: `docs/progress/evidence/phase-10/P10-01.md`.

### P10-02. Build the synchronized source viewer and region processing

Do this: Synchronize waveform and spectrogram with playhead, zoom, scroll, selection, region bounds, and original and processed toggle, show multichannel views only for actual formats, offer per-region processing only when a manifest declares it, otherwise show whole-file only, and track cache invalidation with undo and redo.
Implements: WORK-06, WORK-07.
Check: Run `npm run harness -- --scenario workbench-source-viewer`. The expected result is `PASS workbench-source-viewer` with synchronized playhead positions in the recorded events. A failing result is a desynchronized view, a fabricated channel, or region controls offered without a declaration.
Evidence: `docs/progress/evidence/phase-10/P10-02.md`.

### P10-03. Build chains, recipes, and error recovery

Do this: Build ordered per-file and per-region steps with tool IDs, pinned module and tool versions, schemas, values, presets, conditional visibility, per-step input and output, variable counts, enable state, insert, remove, reorder, undo, redo, declared bypass or a disabled bypass with reason, and chain error recovery.
Implements: WORK-08, WORK-11.
Check: Run `npm test -- workbench-chain-recipe`. The expected result is passing tests for reorder with undo, disabled bypass with reason, and recovery from one failed step. A failing result is a lost recipe pin, an enabled undeclared bypass, or a chain that needs a shell redesign to add the sample step.
Evidence: `docs/progress/evidence/phase-10/P10-03.md`.

### P10-04. Build original versus processed audition and export

Do this: Support original, processed, retained, and candidate audition with separate meters, format, synchronized playhead, honest loudness availability with `not loudness matched` when absent, and no renderer DSP, and build export with declared format choices, previewed conversion, confirmed overwrite, verification, and safe partial-output handling.
Implements: WORK-09, WORK-10.
Check: Run `npm run harness -- --scenario workbench-audition-export`. The expected result is `PASS workbench-audition-export` with supported, requested, actual, and fallback formats recorded. A failing result is a silent conversion, an overwritten original, a renderer DSP call, or a partial output presented as complete.
Evidence: `docs/progress/evidence/phase-10/P10-04.md`.

### P10-05. Build N-stem separation, audition, and per-stem controls

Do this: Render N unlabeled mock separation elements with variable N, no assumed fixed stems, suggestion-only labels, user names and colors, audition and solo as primary identification with no accidental multi-stem playback, supplied per-stem meter, waveform, and spectrogram, and per-stem rename, color, gain, mute, solo, effects, reorder, insert, remove, bypass, reset, lock, render, export, provenance, undo, redo, and preservation.
Implements: WORK-12, WORK-13, WORK-14.
Check: Run `npm run harness -- --scenario workbench-stems`. The expected result is `PASS workbench-stems` for N=0, N=1, and N=many fixtures with no layout shift as N changes. A failing result is a hardcoded stem count, a verified mark on a suggestion, color as the only identifier, or other stems audible during solo.
Evidence: `docs/progress/evidence/phase-10/P10-05.md`.

### P10-06. Build stem recipe save and reapply

Do this: Save and reapply recipes by output index with schema version, per-stem matching policy, preserved user name, color, gain, mute, solo, effect chain, source, versions, parameters, region, format, and resource hints when supplied, safe unknown outputs, supported batch and cache reuse, conflict-safe edit preservation, and no stale audition reuse.
Implements: WORK-15, WORK-16.
Check: Run `npm run harness -- --scenario workbench-stem-recipe`. The expected result is `PASS workbench-stem-recipe` for the crowd and voice motivating flow against mock unlabeled elements. A failing result is an assumed element identity, a lost user name, a reused stale audition, or a recipe that overwrites the source file.
Evidence: `docs/progress/evidence/phase-10/P10-06.md`.

### P10-07. Build spatial, multichannel, and format seams only as declared

Do this: Express channel layouts, spatial formats, sample rate, bit depth, container, metadata, variable counts, routing, and object parameters through manifests, render supplied spatial visualizations with provenance and text alternatives, reject unknown or incompatible formats safely with backend-listed conversions only, and build no fixed 3D controls and no 3D support claim.
Implements: WORK-18, WORK-19, WORK-20, WORK-21, WORK-22, WORK-23, WORK-24, WORK-25, CORE-SCOPE-07.
Check: Run `npm test -- workbench-spatial-formats`. The expected result is passing tests for one declared multichannel fixture, one rejected unknown fixture with supported list and reason, and one explicit derived conversion with the original preserved. A failing result is a silently dropped or downmixed channel, invented stereo, or a format conversion with no preview.
Evidence: `docs/progress/evidence/phase-10/P10-07.md`.

### P10-08. Build Workbench Fabian authority at mock depth

Do this: Let mock-backed Fabian inspect source, recipe, and output, propose chains, edits, mixes, renders, queue changes, and resource choices within authority, apply edits only when the mock contract declares file, region, authority, verification, and recovery support, otherwise show Suggest with a disabled state and reason, and forbid invented outputs, stem meaning, formats, hardware, licenses, permissions, original deletion, output overwrite, Live safety changes, lock raising, reservation reduction, signature bypass, download approval, arbitrary code, and audio sending.
Implements: WORK-26, WORK-27, CORE-SCOPE-06.
Check: Run `npm test -- workbench-fabian`. The expected result is passing tests for one permitted proposal, one blocked application with reason, and one cancelled suggestion. A failing result is an applied edit without a declaration, a raised user lock, or any invented label in the output log.
Evidence: `docs/progress/evidence/phase-10/P10-08.md`.

### P10-09. Prove the real-time separation seam without claiming production support

Do this: Render the real-time variant seam with N runtime stems, backend-declared quality presets, measured latency only, no promised time or fake ETA, no quality claim beyond the mock report, Live priority for CPU, GPU, VRAM, disk, and thermal capacity, and disabled unsupported controls with reasons.
Implements: WORK-03, WORK-17.
Check: Run `npm run harness -- --scenario workbench-realtime-seam`. The expected result is `PASS workbench-realtime-seam` with measured latency values from the mock engine and quality unchanged unless policy permits a change. A failing result is a promised latency, a silently lowered quality, a second silent Live output, or Live dropout in the recorded metrics.
Evidence: `docs/progress/evidence/phase-10/P10-09.md`.

### P10-10. Persist Workbench state and prove Live independence

Do this: Persist per-mode layout, panels, selections, scroll, undo, recipe, project, output, inspection, resource, and job filters, preserve work across mode switches, keep file views useful when Live is hidden, and prove the Live-only smoke test still passes with Workbench data present.
Implements: WORK-28, WORK-29, WORK-30, WORK-31, WORK-32.
Check: Run `npm run harness -- --scenario workbench-persistence-live-safe` and then the Live-only smoke command recorded in Phase 07. The expected result is `PASS workbench-persistence-live-safe` and exit code 0 from the Live-only smoke test. A failing result is cancelled work after a mode switch, a dead-end empty state, or any Live regression.
Evidence: `docs/progress/evidence/phase-10/P10-10.md`.

### P10-11. Capture the Gate 5 review package

Do this: Capture the Workbench shell, file library, source viewer, chain, stem mixer with several N values, recipe view, export dialog, spatial fixture view, and empty state, with changed files, tests, and known gaps listed as designed seams versus built behaviour.
Implements: WORK-31, CORE-VIS-17.
Check: Run `ls docs/design-reviews/gate-5`. The expected result is exit code 0 with one named screenshot per listed surface. A failing result is a missing surface or a seam presented as production behaviour.
Evidence: `docs/progress/evidence/phase-10/P10-11.md`.

## Artifacts

Produce the runnable Workbench mock demo build, stem and recipe harness evidence, spatial and format evidence, the Gate 5 package, and a build identity file at `docs/progress/evidence/phase-10/build-identity.md`. The demo is labelled mock-backed wherever a module or model would be required in production.

## Owner review. Gate 5

The builder stops for owner approval at Gate 5. The owner reviews these exact artifacts in `docs/design-reviews/gate-5/`: the Workbench shell screenshot, the file library screenshot, the source viewer screenshot, the chain screenshot, the stem mixer screenshots for N=0, N=1, and N=many, the recipe screenshot, the export screenshot, the spatial fixture screenshot, and the empty-state screenshot, plus the known-gaps list from `docs/progress/evidence/phase-10/P10-11.md`. The builder records what it sees in each screenshot in the P10-11 evidence file. If the builder cannot view images, the evidence file says so and the owner gate carries the visual judgment. The module manager, stem mixer, and queue also receive owner taste review in this phase if reached, per CORE-VIS-17.

## Stop block

First, update `docs/progress/ui-build-progress.md` with what was completed, what evidence exists, decisions made, open issues, anything BLOCKED, the Gate 5 status, and the exact first action of Phase 11. Second, leave the working tree in a clean state that shows only intended changes, and say so. Third, print this message and then stop all work: "PHASE 10 COMPLETE. I will not continue until you run /compact and tell me to continue."
