# Phase 12. Acceptance

## Goal

Verify the delivered UI from a clean checkout with a clean install and build, run every check and scenario, walk the mock engine end to end, prove requirement coverage, and produce the acceptance report with a short owner demo script and a known-gaps list. This phase builds no new feature.

## Read first

Read `docs/prompts/requirements-index.md`, `docs/prompts/core/phasing-documentation-and-done.md` (CORE-DOC-01 to CORE-DOC-03, CORE-FINAL-01), `docs/prompts/ui-build-prompt-modules-jobs.md` section M7 (MOD-57 to MOD-71), and every evidence index entry in `docs/progress/ui-build-progress.md`. Read the Phase 11 deferred boundary record from P11-12.

## Regression step

Run `git status`. Then run the full regression command recorded in the progress file, which is every earlier phase check command in order. The expected result is exit code 0 from each command. A failing result is any failure, and the builder fixes the cause or records the item BLOCKED with evidence. The builder never weakens a check to reach acceptance.

## Items

### P12-01. Verify the clean checkout, install, and build

Do this: Clone or export the committed tree into a clean directory, run a clean dependency install from the lockfile, run the recorded build command, and record the full build identity.
Implements: CORE-DOC-02, CORE-PERF-04.
Check: Run the install and build commands recorded in the progress file in the clean directory. The expected result is exit code 0 from install and build and a build identity with commit, version, lockfile hash, OS, hardware, accelerator, display scale and rate, caches, installed modules and versions, and resource policy. A failing result is any nonzero exit, any missing identity field, or a build that passes only in the dirty working tree.
Evidence: `docs/progress/evidence/phase-12/P12-01.md` and `docs/progress/evidence/phase-12/build-identity.md`.

### P12-02. Run the full test suite and every harness scenario

Do this: Run every recorded unit, component, state, protocol, layout, docking, visual, module, and job test, then run every recorded harness scenario including the original scenario set, the fault set, accessibility, performance, Global Panic renderer-frozen, governor Live priority, stale data, safe mode, and module verification controls.
Implements: CORE-DOC-03, CORE-HARN-02, CORE-HARN-03, CORE-SAFE-02, CORE-SAFE-06, MOD-41, MOD-63.
Check: Run `npm test` and then the recorded full harness command. The expected result is exit code 0 from the test suite and `PASS` for every scenario in the recorded list. A failing result is any nonzero exit, any `FAIL` line, any skipped scenario without a BLOCKED record, or any evidence file older than the clean build.
Evidence: `docs/progress/evidence/phase-12/P12-02.md`.

### P12-03. Walk the mock engine end to end

Do this: Walk first run, reference selection, a Fabian state change, a bake and swap, A/B audition, Global Panic and reverse, disconnect and reconnect with stale commands rejected, safe mode entry and bypass-only refusal without snapshot capability, and a clean quit, recording each step against the mock engine.
Implements: CORE-PERS-01, LIVE-29, CORE-FAB-01, LIVE-15, LIVE-19, CORE-SAFE-02, CORE-PROC-07, CORE-SAFE-06, CORE-PROC-05.
Check: Run `npm run harness -- --scenario acceptance-walkthrough`. The expected result is `PASS acceptance-walkthrough` with one timestamped evidence line per walkthrough step. A failing result is any step missing, any stale command applied after reconnect, any restored display before confirmation, or any simulated production restore.
Evidence: `docs/progress/evidence/phase-12/P12-03.md`.

### P12-04. Verify fresh Live-only, empty, failure, and resource-pressure states

Do this: Prove the fresh Live-only install works with no download, the Workbench empty state offers Module Manager and return to Live, a failed module fixture leaves Live intact, and maximum mock offline load does not degrade measured Live latency.
Implements: CORE-SHELL-05, LIVE-01, MOD-03, MOD-41.
Check: Run `npm run harness -- --scenario-set acceptance-states`. The expected result is `PASS acceptance-states` with the Live-only smoke test at exit code 0 in the no-module fixture. A failing result is a required download, a dead-end empty state, Live damage from the failed fixture, or any Live budget miss under load.
Evidence: `docs/progress/evidence/phase-12/P12-04.md`.

### P12-05. Run the requirements coverage check

Do this: Run a script that reads `docs/prompts/requirements-index.md`, extracts every requirement ID, searches every checklist item Implements list and the explicit deferred list in the acceptance report, and fails if any ID is absent from both.
Implements: CORE-DOC-01, CORE-DOC-03.
Check: Run `npm run coverage`. The expected result is exit code 0 and a coverage report that lists the total ID count, the covered count, the deferred count, and zero missing IDs. A failing result is exit code 1, any missing ID printed by the script, or a deferred entry with no reason.
Evidence: `docs/progress/evidence/phase-12/P12-05.md` and `docs/progress/evidence/phase-12/coverage-report.md`.

### P12-06. Record the explicit deferred list

Do this: List every uncovered-by-implementation ID in the acceptance report with its reason, covering at minimum the owner-unaccepted suggestions MOD-73, MOD-74, MOD-75, MOD-76, MOD-77, MOD-78, MOD-79, MOD-80, MOD-81, MOD-82, MOD-83, MOD-84, MOD-85, MOD-86, MOD-87, MOD-88, MOD-89, and MOD-90, CORE-PHASE-01 deferred scope unless promoted, WORK-31 deferred pseudo-DAW items, production module and model behaviour beyond mock seams, and any BLOCKED item with its owner question.
Implements: CORE-PHASE-01, WORK-31, MOD-72 to MOD-90.
Check: Run `grep -n "MOD-73" docs/progress/evidence/phase-12/acceptance-report.md`. The expected result is the deferred list entry for MOD-73 to MOD-90 with reasons. A failing result is any deferred ID without a reason or any suggestion presented as built.
Evidence: `docs/progress/evidence/phase-12/P12-06.md`.

### P12-07. Write the acceptance report

Do this: Write the acceptance report with per-area Pass, Partial, or Blocked status, built and not built items, screenshots and clips, measurements and tests, performance baseline, accessibility, regressions, defects, decisions, assumptions, deviations, conflicts checked, open questions including every open OWNER-DECIDES item, files changed, build identity, and the next milestone.
Implements: CORE-DOC-02, CORE-FINAL-01, MOD-71.
Check: Run `test -f docs/progress/evidence/phase-12/acceptance-report.md`. The expected result is exit code 0 and a report whose empty sections say not run or not applicable with reasons. A failing result is a missing section, a Pass claim with no evidence path, or an unlisted OWNER-DECIDES item.
Evidence: `docs/progress/evidence/phase-12/P12-07.md`.

### P12-08. State the coverage limit plainly in the report

Do this: Write this sentence in the acceptance report exactly: "The coverage script proves presence, not quality."
Implements: CORE-DOC-03.
Check: Run `grep -F "The coverage script proves presence, not quality." docs/progress/evidence/phase-12/acceptance-report.md`. The expected result is exit code 0 with the sentence printed once. A failing result is exit code 1 or any wording that claims the script proves quality.
Evidence: `docs/progress/evidence/phase-12/P12-08.md`.

### P12-09. Write the short owner demo script

Do this: Write a demo script of at most ten steps that the owner can run against the mock engine covering first run, reference selection, a Fabian change, a bake and swap, Global Panic and reverse, disconnect and reconnect, and safe mode, with expected on-screen results per step.
Implements: CORE-DOC-02, CORE-FINAL-01.
Check: Run `test -f docs/progress/evidence/phase-12/owner-demo-script.md`. The expected result is exit code 0 and a script with no more than ten numbered steps. A failing result is a missing step, a step that needs a production backend, or a step with no expected result.
Evidence: `docs/progress/evidence/phase-12/P12-09.md`.

### P12-10. List known gaps and defects honestly

Do this: List every known gap, defect, Partial status, BLOCKED item, unrun check, unavailable manual accessibility path, and mock-only seam in the acceptance report with its requirement IDs and evidence paths.
Implements: CORE-DOC-02, CORE-DOC-03.
Check: Run `npm run smoke`. The expected result is exit code 0 and a smoke check that finds the known-gaps heading and at least one entry per Partial or BLOCKED item in the progress file. A failing result is a Partial item with no gap entry or a gap with no requirement ID.
Evidence: `docs/progress/evidence/phase-12/P12-10.md`.

## Artifacts

Produce the clean-checkout build, the full-run evidence, the acceptance walkthrough evidence, the coverage report, the acceptance report at `docs/progress/evidence/phase-12/acceptance-report.md`, the owner demo script, and the final build identity file.

## Owner review

The owner reviews the acceptance report, the owner demo script, the coverage report, and the known-gaps list. The builder records what it sees in the walkthrough screenshots in the P12-03 evidence file. If the builder cannot view images, the evidence file says so and the owner demo carries the visual check. Acceptance is the owner's decision. The builder does not mark the product accepted on its own authority.

## Stop block

First, update `docs/progress/ui-build-progress.md` with what was completed, what evidence exists, decisions made, open issues, anything BLOCKED, and the exact first action of the next milestone. Second, leave the working tree in a clean state that shows only intended changes, and say so. Third, print this message and then stop all work: "PHASE 12 COMPLETE. I will not continue until you run /compact and tell me to continue."
