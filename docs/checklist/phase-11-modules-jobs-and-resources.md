# Phase 11. Modules, jobs, and resources

## Goal

Build the module, job, hardware, and resource-governor seams to designed depth against mock fixtures: manifest extension, the Module Manager surface, requirement acquisition with verification, hardware awareness, scheduling with Live priority, chains and job lifecycle, and step-boundary checkpoint and resume. Production catalogues, models, and downloads stay outside this build unless the owner accepts them. Suggested additions MOD-73 to MOD-90 are not built in this phase.

## Read first

Read `docs/prompts/ui-build-prompt-modules-jobs.md` (MOD-01 to MOD-71), `docs/prompts/core/first-run-persistence-and-privacy.md` (CORE-PERS-05 to CORE-PERS-08), `docs/decisions/v7-module-trust-and-integrity.md`, `docs/decisions/v7-module-requirement-acquisition.md`, `docs/decisions/v7-job-ownership-and-lifecycle.md`, and `docs/decisions/v7-parallel-job-policy.md`. Read the Gate 5 decision recorded in the progress file. Do not start this phase until Gate 5 is approved.

## Regression step

Run `git status`. Then run every Phase 01 to Phase 10 check command recorded in the progress file, including the Workbench stem recipe and Live safety scenarios. The expected result is exit code 0 from each command. A failing result is any earlier failure, and the builder fixes it before module work.

## Items

### P11-01. Build the module manifest extension and zero-shell-change proof

Do this: Preserve every Live manifest field, add execution mode, resource profile, I/O contract, long-running behaviour, license, trust, and compatibility fields from MOD-11 to MOD-17, keep supplied strings inert, fail unknown capabilities safely, and prove that one sample tool of each kind registers with one manifest and one registration entry and no shell change.
Implements: MOD-04, MOD-10, MOD-11, MOD-12, MOD-13, MOD-14, MOD-15, MOD-16, MOD-17, MOD-18, MOD-19, CORE-PHASE-04.
Check: Run `npm test -- module-manifest-extension`. The expected result is passing tests for one offline tool, one real-time tool, one AI model fixture, one separation fixture, one spatial fixture, and one agent fixture. A failing result is any shell file changed by registration, any invented field value, or any unknown capability rendered as available.
Evidence: `docs/progress/evidence/phase-11/P11-01.md`.

### P11-02. Build the Module Manager workspace surface

Do this: Build catalog, search and filter, inspect, install, update, remove, repair, disable and enable, verify, download, cancel, retry, conditional rollback, offline install, disk use, version compatibility, license and attribution, hardware requirements, progress, and failure surfaces using only backend fixture states.
Implements: MOD-02, MOD-20, MOD-21, MOD-22, MOD-23.
Check: Run `npm run harness -- --scenario module-manager-surface`. The expected result is `PASS module-manager-surface` with installed, available, incompatible, update-available, failed, disabled, paused-download, verifying, and unknown fixtures each rendered once. A failing result is an invented state, a promised hardware capability, or a verified license claimed from a name alone.
Evidence: `docs/progress/evidence/phase-11/P11-02.md`.

### P11-03. Negative control. Prove module verification blocks tampered artifacts

Do this: Verify checksum, signature, publisher, version, license, attribution, dependencies, and post-install checks for one valid fixture and one tampered fixture, and prove that the tampered artifact cannot become active, cannot silently fall back to an unsigned, incompatible, unverified, older, internet, cloud, third-party, or arbitrary local source, and leaves the prior working version intact.
Implements: MOD-25, MOD-26, MOD-63.
Check: Run `npm test -- module-verification`. The expected result is one pass for the valid fixture and one recorded rejection with classification for the tampered fixture. A failing result is activation of the tampered fixture. The tampered fixture is the negative control. It proves the verification check can fail a real artifact path.
Evidence: `docs/progress/evidence/phase-11/P11-03.md`.

### P11-04. Build requirement acquisition with pre-confirmation totals

Do this: On an explicit user pick and confirmation of shown terms, check all requirements, show total download and installed sizes, contents, sources, destinations, missing and unsatisfiable items, hardware, disk, network, license, permission, trust, verification, version, update and uninstall impact, incompatible jobs, current installs, rollback, and the offline alternative first, check free disk first, auto-acquire only missing downloadable requirements with no per-dependency choice, block and explain every unsatisfiable class, and only detect, report, and instruct for system-level requirements.
Implements: MOD-05, MOD-06, MOD-07, MOD-08, MOD-09, MOD-24, MOD-36, MOD-37.
Check: Run `npm run harness -- --scenario module-acquisition`. The expected result is `PASS module-acquisition` with a recorded totals screen, one auto-acquired downloadable fixture requirement, one blocked physical-hardware fixture, and one detected-only driver fixture. A failing result is a missing total, a silently skipped requirement, a per-dependency prompt, or any attempted system-level installation.
Evidence: `docs/progress/evidence/phase-11/P11-04.md`.

### P11-05. Build hardware awareness without invented facts

Do this: Show declared required, recommended, minimum, peak, actual, available, and scratch needs plus RAM, VRAM, accelerator, CPU features, CPU-only support, disk, sizes, speed class, concurrency, overhead, chunking, batch, precision, offload, OS, and architecture per module and model, show current, total, available, Live-reserved, used, committed, and headroom capacity when reported, and show `supported`, `unsupported`, and `unknown` honestly with `unknown` never treated as `unsupported`.
Implements: MOD-31, MOD-32, MOD-33, MOD-34, MOD-35, MOD-38.
Check: Run `npm test -- hardware-awareness`. The expected result is passing tests for supported, unsupported, unknown, insufficient, stale, conflicting, and not-tested fixtures with no invented speed, time, ETA, VRAM, RAM, disk, thermal, or power value. A failing result is a promised GPU capability, an unknown shown as unsupported, or a missing unverifiable-items list before install.
Evidence: `docs/progress/evidence/phase-11/P11-05.md`.

### P11-06. Build the resource governor with a Live priority negative control

Do this: Watch honest usage and capacity indicators, schedule parallel and sequential work per resource, module, job, file, step, and stem with auto-scheduling, Live reservation, and sequential fallback by default, let user overrides apply only inside hard safety, Live priority, OS, module, license, disk, memory, sandbox, and backend maximum limits, and pause, throttle, reduce, defer, or cancel optional work at completed step boundaries when Live needs capacity.
Implements: MOD-39, MOD-40, MOD-41, MOD-42.
Check: Run `npm run harness -- --scenario governor-live-priority`. The expected result is `PASS governor-live-priority` with Live mock latency inside budget during maximum offline load and jobs held as `paused_for_live` or `throttled` with reasons. A failing result is any Live dropout or budget miss during the scenario. The negative control is a second run with the reservation deliberately set to zero in the mock-only fixture. The expected control result is a recorded Live degradation or an explicit block. If the governor still claims full safety with zero reservation, the check fails.
Evidence: `docs/progress/evidence/phase-11/P11-06.md`.

### P11-07. Build chains, recipes, and the job model

Do this: Build versioned exportable recipes with steps, pins, parameters, conditions, formats, variable N mapping, mix state, provenance, cache and error policy, and no secrets, build chain editing with validation and preview and atomic undoable edits, and show per-job and per-step states, progress, attempts, logs, errors, checkpoints, and resources without collapsing per-step and per-job state.
Implements: MOD-45, MOD-46, MOD-47, MOD-48, MOD-49.
Check: Run `npm test -- chain-recipe-job-model`. The expected result is passing tests for one multi-file chain, one rejected invalid recipe, and one job with distinct per-step states. A failing result is an ETA without a backend value, a percentage without a known total, a secret in an exported recipe, or collapsed step and job states.
Evidence: `docs/progress/evidence/phase-11/P11-07.md`.

### P11-08. Build pause, resume, cancel, retry, reorder, cache, and history controls

Do this: Pause scheduling at step boundaries, resume only after revalidation with no duplicate side effects, cancel queued work immediately and running work only after confirmation with partial cleanup, retry as a new safe attempt that does not repeat completed steps unless invalidation or policy requires it, reorder and prioritize atomically inside scheduler and safety limits, continue independent work after per-step failure while blocking dependents, reuse only verified deterministic cache entries, and retain bounded exportable history with no secrets, audio, or weights.
Implements: MOD-50, MOD-51, MOD-52.
Check: Run `npm run harness -- --scenario job-controls`. The expected result is `PASS job-controls` with cancelled, failed, and completed states kept separate and history intact after dismissal. A failing result is a claimed stop before confirmation, a repeated completed step, a stale cache output used, or erased failure evidence.
Evidence: `docs/progress/evidence/phase-11/P11-08.md`.

### P11-09. Build step-boundary checkpoint and resume with honest close behaviour

Do this: Resume jobs at completed step boundaries only, restart interrupted steps from the beginning, offer finer resume only for modules declaring `finerResumeSupport` with default `none` `[ASSUMPTION]`, state before close or quit which running steps restart, which completed steps do not, and what happens to queued steps, treat jobs as service-owned by default `[ASSUMPTION]`, keep window-close background work visible and chosen, keep Stop Audio Live-only, resolve jobs explicitly on Quit Everything, allow no automatic next-launch resume without revalidation and policy, and keep Fabian Pause from pausing user-started jobs unless explicitly requested.
Implements: MOD-43, MOD-44, MOD-53, MOD-54, CORE-PROC-03, CORE-PROC-05.
Check: Run `npm run harness -- --scenario job-checkpoint-resume`. The expected result is `PASS job-checkpoint-resume` with an interrupted step restarted from its beginning and completed outputs preserved. A failing result is resumed partial inference, a duplicated non-idempotent side effect, a silently killed job on close, or an automatic resume with stale source data.
Evidence: `docs/progress/evidence/phase-11/P11-09.md`.

### P11-10. Build module removal, repair, update, and storage separation

Do this: Before removal show affected jobs, recipes, references, pinned recipes, dependency sharing, data, licenses, disk reclaimed, and safe order, mark affected recipes incompatible and disabled while preserving parameters, originals, and outputs, remove shared dependencies only when no installed module needs them, store shared compatible dependencies once and conflicting versions in isolated per-module environments, remove code, weights, and cache separately with confirmed cache and artifact deletion, repair only by re-verification and compatible restoration, update only on explicit user initiation with permission, verification, compatibility, migration, rollback, and active-job safety, and keep originals, outputs, recipes, checkpoints, active modules, and in-use files safe.
Implements: MOD-27, MOD-28, MOD-29, MOD-30, MOD-55, MOD-56, MOD-62, MOD-65, MOD-70.
Check: Run `npm test -- module-lifecycle-storage`. The expected result is passing tests for one safe removal with an unused dependency offered, one blocked shared-dependency removal, one verified repair, and one rejected unsigned update fixture. A failing result is a silently broken recipe, a deleted original by default, a shared dependency removed while in use, or any automatic update check recorded.
Evidence: `docs/progress/evidence/phase-11/P11-10.md`.

### P11-11. Apply the conflict review checklist to the built seams

Do this: Walk MOD-57 to MOD-71 against the built code and record pass, fail, or not applicable with evidence for network, formats, one-bake, one-session, no-auto-update, trust, telemetry, ownership, close, stop, quit, latency, packaging, and documentation rules.
Implements: MOD-57, MOD-58, MOD-59, MOD-60, MOD-61, MOD-62, MOD-63, MOD-64, MOD-65, MOD-66, MOD-67, MOD-68, MOD-69, MOD-70, MOD-71.
Check: Run `npm run smoke`. The expected result is exit code 0 and a conflict checklist evidence file with one row per MOD-58 to MOD-71 item. A failing result is a row with no evidence path or a waived safety row with no owner record.
Evidence: `docs/progress/evidence/phase-11/P11-11.md`.

### P11-12. Record the deferred and suggested boundary

Do this: Record every MOD-72 to MOD-90 suggestion and every CORE-PHASE-01 deferred item as not built, with the reason that the owner has not accepted it or promoted it, and build none of them in this phase.
Implements: MOD-72 to MOD-90, CORE-PHASE-01, CORE-RULE-07.
Check: Run `grep -R "MOD-73" docs/progress/evidence/phase-11`. The expected result is the deferred boundary record listing MOD-73 to MOD-90 as not built. A failing result is any suggestion implemented without an owner acceptance record or any deferred item built silently.
Evidence: `docs/progress/evidence/phase-11/P11-12.md`.

## Artifacts

Produce the runnable mock-backed module and job demo build, module verification and acquisition evidence, governor negative-control evidence, checkpoint and resume evidence, the conflict checklist record, and a build identity file at `docs/progress/evidence/phase-11/build-identity.md`. Label every mock-only module, model, download, and hardware result as mock in the demo.

## Owner review

The module manager, stem mixer, and queue receive owner taste review in this phase if reached, per CORE-VIS-17. The owner reviews the Module Manager screenshots, the queue screenshots, and the stem mixer screenshots saved under `docs/design-reviews/phase-11/` during P11-02, P11-07, and P10-05. The builder records what it sees in each screenshot in the matching evidence file. If the builder cannot view images, the evidence file says so and the owner review carries the judgment. No numbered gate is waived by this review.

## Stop block

First, update `docs/progress/ui-build-progress.md` with what was completed, what evidence exists, decisions made, open issues, anything BLOCKED, and the exact first action of Phase 12. Second, leave the working tree in a clean state that shows only intended changes, and say so. Third, print this message and then stop all work: "PHASE 11 COMPLETE. I will not continue until you run /compact and tell me to continue."
