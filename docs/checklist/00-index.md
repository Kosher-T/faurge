# FAURGE UI build checklist. Index

This index is the builder entry point for the FAURGE UI build. The detailed contract is in `docs/prompts/ui-build-prompt-core.md` and the files it links. Requirement IDs are listed in `docs/prompts/requirements-index.md`. The builder does not rely on chat memory. Everything needed to continue lives in `AGENTS.md`, this index, the phase files, and `docs/progress/ui-build-progress.md`.

## Closed loop rule

Build, run the check, read the actual output, fix what fails, and run the check again until it passes. A checkbox is marked done only when its evidence file exists at the path named in the item. A check may never be weakened, skipped, or deleted to make it pass. If work is blocked, mark the item `BLOCKED` in the progress file with the reason. Never skip an item silently. Every safety-critical check includes a negative control. The negative control is a deliberate fault that proves the check can fail. Safety-critical checks are Global Panic independence from the renderer, safe mode, stale data handling, the Live priority rule, and module verification.

## Resume protocol

After any compaction or restart, the builder reads `AGENTS.md`, then this index, then `docs/progress/ui-build-progress.md`, then the current phase file, and only the prompt files that the phase file names. The builder then runs `git status` and the regression step for the current phase before continuing. After each completed item, the builder appends one line to `docs/progress/ui-build-progress.md`. The line contains the item ID, the evidence path, and the result. This running update means an unexpected context loss costs almost nothing.

## Prompt entry points

- Core index: `docs/prompts/ui-build-prompt-core.md`. It maps each task type to the split Core file to read.
- Split Core files: `docs/prompts/core/working-rules-and-scope.md`, `process-protocol-and-service.md`, `mock-framework-and-performance.md`, `visual-direction-and-review-gates.md`, `shell-layout-and-authority.md`, `visualizers-motion-tokens-and-harness.md`, `safety-faults-and-global-panic.md`, `first-run-persistence-and-privacy.md`, `platform-and-accessibility.md`, and `phasing-documentation-and-done.md`.
- Live addendum: `docs/prompts/ui-build-prompt-live.md`.
- Workbench addendum: `docs/prompts/ui-build-prompt-workbench.md`.
- Modules and Jobs addendum: `docs/prompts/ui-build-prompt-modules-jobs.md`.
- Requirements index: `docs/prompts/requirements-index.md`.
- Platform contract: `docs/platform.md` and `docs/platform-differences.md`.
- Progress file: `docs/progress/ui-build-progress.md`. The builder creates it in Phase 01 if the seed file is absent.

## Phases

| Phase | File | Goal in one sentence |
|---|---|---|
| 01 | `docs/checklist/phase-01-foundations-mock-and-protocol.md` | Create the project skeleton, protocol contracts, deterministic mock service, and evidence conventions. |
| 02 | `docs/checklist/phase-02-framework-spike-and-performance.md` | Prove the framework choice with a representative spike measured against the core-app budgets. |
| 03 | `docs/checklist/phase-03-design-directions-and-tokens.md` | Produce two design directions, the token foundation, and the Gate 1 owner review package. |
| 04 | `docs/checklist/phase-04-core-and-shell.md` | Build the Core and the shared shell with the Live default layout and pass Gate 2. |
| 05 | `docs/checklist/phase-05-visualizers-motion-and-harness.md` | Build visualizers, motion, and the frame harness and pass Gate 3. |
| 06 | `docs/checklist/phase-06-docking-workspaces-and-notifications.md` | Build docking, workspaces, notifications, the command palette, and settings and pass Gate 4. |
| 07 | `docs/checklist/phase-07-live-processing.md` | Build the Live processing surface for references, chain, Genesis, Ursula, baking, A/B, and Fabian memory. |
| 08 | `docs/checklist/phase-08-safety-lifecycle-and-recovery.md` | Prove Global Panic, safe mode, lifecycle handling, device protection, faults, and diagnostics. |
| 09 | `docs/checklist/phase-09-first-run-persistence-platform-accessibility.md` | Complete first run, persistence, memory, privacy, platform routing, and accessibility. |
| 10 | `docs/checklist/phase-10-workbench-designed-surface.md` | Build the designed Workbench surface at mock-proven depth and pass Gate 5. |
| 11 | `docs/checklist/phase-11-modules-jobs-and-resources.md` | Build the module, job, hardware, and resource-governor seams at designed depth with verification controls. |
| 12 | `docs/checklist/phase-12-acceptance.md` | Verify a clean checkout end to end, prove requirement coverage, and produce the acceptance report with an owner demo script. |

## Evidence conventions

Evidence for an item lives at the path named in that item. The default root is `docs/progress/evidence/phase-NN/`. Each evidence file records the item ID, the exact command, the actual output summary, the build identity, and Pass, Fail, or Blocked. Build identity follows CORE-DOC-02. It includes commit, version, lockfile hash where a lockfile exists, OS, hardware, accelerator, display scale and rate, caches, installed modules and versions, and resource policy. Screenshots and clips for review gates live under `docs/design-reviews/gate-N/`. Harness baselines live under `docs/harness/`.

## Commands the builder establishes in Phase 01

Phase 01 creates the project scripts and records the exact commands in `docs/progress/ui-build-progress.md`. Later phases use the recorded commands without renaming them silently. The expected script names are `npm test`, `npm run build`, `npm run harness`, and `npm run smoke`. A harness run names one scenario, for example `npm run harness -- --scenario global-panic-renderer-frozen`. A passing harness run exits with code 0, prints `PASS <scenario>`, and writes its evidence file. A failing harness run exits with a nonzero code, prints `FAIL <scenario>`, or writes no evidence file. Any of those outcomes is a failing result.

## Stop rule

Every phase file ends with a stop block. The builder follows the stop block exactly, prints the phase completion message, and stops all work. The builder never starts the next phase after a stop block without the owner's explicit go-ahead.
