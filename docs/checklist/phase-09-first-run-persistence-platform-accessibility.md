# Phase 09. First run, persistence, platform, and accessibility

## Goal

Complete first run, session and memory persistence, privacy and network policy, shared platform routing, and WCAG 2.2 AA accessibility for the delivered Live surface. Platform behaviour uses one adapter per layer with identical method names per OS.

## Read first

Read `docs/prompts/core/first-run-persistence-and-privacy.md` (CORE-PERS-01 to CORE-PERS-08), `docs/prompts/core/platform-and-accessibility.md` (CORE-PLAT-01 to CORE-PLAT-11, CORE-A11Y-01), `docs/platform.md`, and `docs/platform-differences.md`. Read the Phase 08 safety evidence named in the progress file.

## Regression step

Run `git status`. Then run every Phase 01 to Phase 08 check command recorded in the progress file, including the Global Panic renderer-frozen negative control. The expected result is exit code 0 from each command. A failing result is any earlier failure, and the builder fixes it before first-run work.

## Items

### P09-01. Build the six-step Live first run

Do this: Build at most six skippable Live steps for welcome and two-mode overview, input selection or permission with a live meter, output with a feedback warning, measured latency, references with import and licensing, and autonomy, each with retry, skip, and recovery.
Implements: CORE-PERS-01.
Check: Run `npm run harness -- --scenario first-run-live`. The expected result is `PASS first-run-live` with a measured or unavailable latency result and no target claimed as met. A failing result is a seventh required step, fabricated input after skipped permission, or a fabricated meter on the finish view.
Evidence: `docs/progress/evidence/phase-09/P09-01.md`.

### P09-02. Explain background operation and Global Panic in first run

Do this: Explain background capture and jobs, Global Panic, OS-wide shortcut registration status, in-app, tray, and OS-wide triggers, no microphone change, separate Stop Audio, diagnostics, the Workbench empty state, and offline use with no download or account requirement, without claiming references are verified.
Implements: CORE-PERS-01, CORE-SAFE-03.
Check: Run `npm test -- first-run-copy`. The expected result is passing tests that find each required explanation string in the first-run fixture. A failing result is a missing explanation, a verified-reference claim, or a required module download.
Evidence: `docs/progress/evidence/phase-09/P09-02.md`.

### P09-03. Persist sessions with versioning, migration, and conflict rules

Do this: Persist per-mode layout, panels, selected reference, Live chain, Workbench project fields already built, presets, autonomy, theme, density, shortcuts, diagnostics, timeline, and first-run state with autosave, versioning, migration, crash recovery, corrupt-session quarantine, safe export, single-writer rules, and no silent overwrite.
Implements: CORE-PERS-02.
Check: Run `npm test -- session-persistence`. The expected result is passing tests for autosave, migration from the prior schema fixture, conflict rejection, and quarantine recovery. A failing result is a silent overwrite, a competing write accepted, or a crash on the corrupt fixture.
Evidence: `docs/progress/evidence/phase-09/P09-03.md`.

### P09-04. Prove service and UI ownership and separate resets

Do this: Keep runtime chain, audio, Fabian, active IR, saved memory, authoritative processing, installed versions, and declared service-side caches and outputs with the service, keep ephemeral view and owned workspace fields with the UI, merge correctly on reconnect, and keep session reset from erasing Fabian memory or Workbench originals.
Implements: CORE-PERS-02, CORE-PERS-03.
Check: Run `npm run harness -- --scenario ownership-and-resets`. The expected result is `PASS ownership-and-resets` with memory and originals intact after session reset and memory changed only after its separate confirmed reset. A failing result is any cross-ownership write or any memory loss on session reset.
Evidence: `docs/progress/evidence/phase-09/P09-04.md`.

### P09-05. Store references and originals with license and recovery data

Do this: Store references and Workbench originals in the per-user directory with metadata, license, stable IDs, preserved originals, separate derived assets, hashes when supplied, actual formats, and missing or corrupt recovery with no silent replacement and no cloud storage.
Implements: CORE-PERS-04.
Check: Run `npm test -- reference-storage`. The expected result is passing tests for import preservation, derived separation, and corrupt recovery. A failing result is a modified original, a missing license field, or a silent replacement in the event log.
Evidence: `docs/progress/evidence/phase-09/P09-05.md`.

### P09-06. Enforce the no-network and no-auto-update policy in the UI

Do this: Use no network for real-time Live processing, Fabian, renderer, engine, native DSP, or models, offer no automatic updates or automatic update checks in v1, fetch no catalog except on Module Manager open or refresh, and start no background schedule.
Implements: CORE-PERS-05, CORE-PERS-06, CORE-PERS-07.
Check: Run `npm run harness -- --scenario network-policy-live`. The expected result is `PASS network-policy-live` with zero network calls recorded during Live mock processing and first run with the catalog closed. A failing result is any recorded network call, any automatic check, or any secret, token, or audio string in a log fixture.
Evidence: `docs/progress/evidence/phase-09/P09-06.md`.

### P09-07. Build the shared system-specifics configuration

Do this: Create the single generated platform configuration at `src/platform/system-specifics.ts` `[ASSUMPTION]` with validated plain values readable by shell, service, engine, renderer, packaging, test, and diagnostic code, and reject unknown, unavailable, incompatible, and invalid combinations safely.
Implements: CORE-PLAT-02, CORE-PLAT-03, CORE-PLAT-04.
Check: Run `npm test -- system-specifics`. The expected result is passing tests for one valid configuration per OS and one rejection per invalid class. A failing result is a second hardcoded platform value in a consumer fixture or an accepted invalid combination.
Evidence: `docs/progress/evidence/phase-09/P09-07.md`.

### P09-08. Build one adapter per layer with startup selection

Do this: Create per-layer adapters with identical method names on `mac`, `windows`, and `linux`, select `macOSPlatformHandler`, `windowsPlatformHandler`, or `linuxPlatformHandler` once at startup through `routePlatform` in `src/platform/platform-routing.ts` `[ASSUMPTION]`, and keep every caller free of OS checks.
Implements: CORE-PLAT-05, CORE-PLAT-06, CORE-PLAT-07, CORE-PLAT-08, CORE-PLAT-09.
Check: Run `npm test -- platform-routing`. The expected result is passing tests that prove one selection per layer, identical method names on all three bodies, and the specified dispatch pattern or the allowed registry form. A failing result is a caller OS branch found by the scan, a method missing on one OS body, or selection repeated per call.
Evidence: `docs/progress/evidence/phase-09/P09-08.md`.

### P09-09. Document unabsorbable platform differences

Do this: List code signing, macOS notarization, permission prompts, tray and notification behaviour, global shortcut availability, audio backends including Gatekeeper, WASAPI, PipeWire, and CoreAudio `[ASSUMPTION]`, native menu and window behaviour, and packaging and verification differences in the adapters and in `docs/platform-differences.md`.
Implements: CORE-PLAT-01, CORE-PLAT-10, CORE-PLAT-11.
Check: Run `npm run smoke`. The expected result is exit code 0 and a registry check that finds each listed difference with its adapter, method, evidence, and verification. A failing result is a difference with no registry row or a claimed absorbed trait that the adapter does not implement.
Evidence: `docs/progress/evidence/phase-09/P09-09.md`.

### P09-10. Meet WCAG 2.2 AA for the delivered surface

Do this: Provide full keyboard access, visible focus, labels, names, roles, values, live-region priority, correct dialog and menu behaviour, Escape, focus restoration, non-color signals, contrast, 200% text scaling, high contrast per theme, forced colours, reduced motion, keyboard docking, visualizer text alternatives and export, explained disabled controls, and unflooded screen-reader announcements.
Implements: CORE-A11Y-01.
Check: Run `npm run harness -- --scenario accessibility-live`. The expected result is `PASS accessibility-live` with keyboard-only completion of first run, mode switch, reference selection, and one bake inspection. A failing result is any keyboard trap, any hover-only action, any missing label, or any announcement flood in the recorded log.
Evidence: `docs/progress/evidence/phase-09/P09-10.md`.

### P09-11. Test platform and accessibility paths together

Do this: Test scaling, microphone permission, tray behaviour, hotplug, keyboard access, screen reader paths for VoiceOver, NVDA or Narrator, and Orca where available, GPU fallback, and error cause with recovery, and record unavailable manual paths honestly.
Implements: CORE-A11Y-01, CORE-PLAT-01.
Check: Run `npm run harness -- --scenario accessibility-platform`. The expected result is `PASS accessibility-platform` or a Partial record that names each unavailable manual path with its reason. A failing result is a claimed screen-reader pass with no recorded path, a missing error cause, or a disabled control with no explanation.
Evidence: `docs/progress/evidence/phase-09/P09-11.md`.

## Artifacts

Produce the runnable first-run build, persistence and ownership evidence, platform routing tests, the updated `docs/platform-differences.md` registry, accessibility evidence, and a build identity file at `docs/progress/evidence/phase-09/build-identity.md`.

## Owner review

No numbered review gate applies in this phase. The owner receives the first-run screenshots and the accessibility evidence with the stop block message. The builder records what it sees in the first-run screenshots in the P09-01 evidence file. If the builder cannot view images, the evidence file says so. If the builder cannot run a manual screen-reader path, the evidence file records Partial with the reason instead of claiming a pass.

## Stop block

First, update `docs/progress/ui-build-progress.md` with what was completed, what evidence exists, decisions made, open issues, anything BLOCKED, and the exact first action of Phase 10. Second, leave the working tree in a clean state that shows only intended changes, and say so. Third, print this message and then stop all work: "PHASE 9 COMPLETE. I will not continue until you run /compact and tell me to continue."
