# Phase 01. Foundations, mock, and protocol

## Goal

Create the project skeleton, the local protocol contracts, the deterministic mock service, and the evidence and progress conventions that every later phase uses. Live remains the first deliverable. No production backend behaviour is invented in this phase.

## Read first

Read `docs/prompts/core/working-rules-and-scope.md` (CORE-RULE-01 to CORE-RULE-08, CORE-SCOPE-01 to CORE-SCOPE-08), `docs/prompts/core/process-protocol-and-service.md` (CORE-PROC-01, CORE-PROC-02, CORE-PROC-07, CORE-PROTO-01 to CORE-PROTO-05), `docs/prompts/core/mock-framework-and-performance.md` (CORE-MOCK-01, CORE-PERF-02), and `docs/prompts/core/phasing-documentation-and-done.md` (CORE-PHASE-04, CORE-DOC-01, CORE-DOC-02). Read `docs/checklist/00-index.md` for the closed loop and resume rules.

## Regression step

No earlier phase exists. Run `git status` and record the starting tree state in the progress file. Run the new project typecheck and lint scripts after Item P01-02 and record their actual output. A failing result is any nonzero exit code or any output that the evidence file does not quote.

## Items

### P01-01. Create the progress file and evidence layout

Do this: Create `docs/progress/ui-build-progress.md` if the seed file is absent, and create the evidence directory convention under `docs/progress/evidence/`.
Implements: CORE-RULE-02, CORE-DOC-02.
Check: Run `test -f docs/progress/ui-build-progress.md`. The expected result is exit code 0 and a progress file that names Phase 01 as the current phase. A failing result is a missing file or a progress file with no current phase line.
Evidence: `docs/progress/evidence/phase-01/P01-01.md`.

### P01-02. Scaffold the frontend project and record the build commands

Do this: Scaffold the Electron, TypeScript, and Vite project structure from CORE-PERF-02, add the `test`, `build`, `harness`, and `smoke` scripts, and record the exact commands in the progress file.
Implements: CORE-PERF-02, CORE-RULE-06.
Check: Run `npm run build`. The expected result is exit code 0 and a build output directory with a recorded build identity. A failing result is a nonzero exit code, a missing output directory, or a build identity that omits commit, version, OS, or lockfile information.
Evidence: `docs/progress/evidence/phase-01/P01-02.md`.

### P01-03. Define the local transport contract without a network listener

Do this: Define the typed local transport for Unix sockets on Linux and macOS and named pipes on Windows, with a per-launch session token kept out of renderer-accessible storage, logs, URLs, diagnostics, and exports.
Implements: CORE-PROTO-01, CORE-PROTO-02.
Check: Run `npm test -- proto-transport`. The expected result is a passing test that proves the token never appears in renderer storage fixtures, log fixtures, or diagnostic fixtures. A failing result is any test output that contains the fixture token string outside the main-process fixture.
Evidence: `docs/progress/evidence/phase-01/P01-03.md`.

### P01-04. Define the message envelope and validation rules

Do this: Implement the envelope fields `msg_id`, `corr_id`, `type`, `version`, `timestamp_mono`, `payload`, and session token, with validation, acknowledgements, ordering, duplicate IDs, idempotency, stale timestamp rejection, and version negotiation.
Implements: CORE-PROTO-03.
Check: Run `npm test -- proto-envelope`. The expected result is passing tests for one valid message and for each rejection case. A failing result is an accepted duplicate ID, an accepted stale timestamp, or a missing acknowledgement in the actual test output.
Evidence: `docs/progress/evidence/phase-01/P01-04.md`.

### P01-05. Define the bounded telemetry data plane

Do this: Implement separate bounded telemetry frames with sequence, monotonic timestamp, source, channel configuration, provenance, and freshness, with coalescing of obsolete frames and dropping of stale frames.
Implements: CORE-PROTO-04, CORE-PROTO-05.
Check: Run `npm run harness -- --scenario telemetry-bounds`. The expected result is `PASS telemetry-bounds` with evidence that queue length stays bounded at maximum mock rate. A failing result is `FAIL telemetry-bounds`, an unbounded queue count in the output, or invented stereo channels in the frame record.
Evidence: `docs/progress/evidence/phase-01/P01-05.md`.

### P01-06. Build the seeded deterministic mock service skeleton

Do this: Create the deterministic mock service with seeded scenarios for Live input, references, classes, disconnect and reconnect, restart, device loss, renderer failure, and background lifecycle, and mark all mock output as mock.
Implements: CORE-MOCK-01, CORE-RULE-03, CORE-RULE-04.
Check: Run `npm run harness -- --scenario mock-determinism`. The expected result is `PASS mock-determinism` with identical event sequence hashes across two seeded runs. A failing result is differing hashes, unmarked mock measurements, or a scenario that requires Workbench mocks for a Live core scenario.
Evidence: `docs/progress/evidence/phase-01/P01-06.md`.

### P01-07. Implement the service lifecycle states in the mock contract

Do this: Model start and attach, starting, running, stopping, disconnected, reconnecting, headless operation, detach and reattach, and session-token resynchronization, with stale command rejection on reconnect.
Implements: CORE-PROC-01, CORE-PROC-02, CORE-PROC-07.
Check: Run `npm test -- service-lifecycle`. The expected result is passing tests that prove a stale command sent after reconnect is rejected and the authoritative snapshot is restored first. A failing result is an applied stale command or a snapshot applied after sequenced events in the actual output.
Evidence: `docs/progress/evidence/phase-01/P01-07.md`.

### P01-08. Record the working rules in the project configuration

Do this: Add project configuration and contributor notes that state the no-invention rule, the unknown-state vocabulary, the mock labelling rule, the no-em-dash rule, and the Live-first rule.
Implements: CORE-RULE-01, CORE-RULE-02, CORE-RULE-03, CORE-RULE-04, CORE-RULE-05, CORE-RULE-06, CORE-RULE-07, CORE-RULE-08, CORE-SCOPE-01.
Check: Run `npm run smoke`. The expected result is exit code 0 and a smoke check that finds each rule string in the configuration files. A failing result is a missing rule string or a rule that claims a backend capability.
Evidence: `docs/progress/evidence/phase-01/P01-08.md`.

### P01-09. Produce the first runnable demo and build identity

Do this: Produce a runnable shell demo that connects to the mock service, shows a marked mock Live state, and records a complete build identity.
Implements: CORE-DOC-02, CORE-PHASE-04.
Check: Run `npm run build` and then `npm run smoke`. The expected result is exit code 0 from both commands and a build identity file with commit, version, lockfile, OS, hardware, accelerator, display, cache, module, and resource policy fields. A failing result is a missing field, a stale commit hash, or a demo that presents mock data as a production measurement.
Evidence: `docs/progress/evidence/phase-01/P01-09.md` and `docs/progress/evidence/phase-01/build-identity.md`.

## Artifacts

Produce the scaffolded project, the protocol contract tests, the mock skeleton, the runnable demo, and the build identity file. Record the exact test and harness commands in `docs/progress/ui-build-progress.md` for later phases.

## Owner review

No review gate applies in this phase. The owner sees the Phase 01 completion message at the stop block.

## Stop block

First, update `docs/progress/ui-build-progress.md` with what was completed, what evidence exists, decisions made, open issues, anything BLOCKED, and the exact first action of Phase 02. Second, leave the working tree in a clean state that shows only intended changes, and say so. Third, print this message and then stop all work: "PHASE 1 COMPLETE. I will not continue until you run /compact and tell me to continue."
