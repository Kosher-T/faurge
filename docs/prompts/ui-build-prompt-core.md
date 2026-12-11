# FAURGE UI Build Prompt v7 Core

This file is the entry point. The requirement text lives in focused files under `docs/prompts/core/`. Nothing was removed in the split. Every requirement now starts with a stable ID. Use `docs/prompts/requirements-index.md` to find the file for any ID. Use `docs/prompts/restructure-changelog.md` to see the before and after text for each clarity fix.

## Read these addenda with the Core

- `docs/prompts/ui-build-prompt-live.md`: Live real-time microphone processing, Fabian, Genesis, Ursula, baking, A/B, safety, calibration, device protection, replay, memory, and Live references.
- `docs/prompts/ui-build-prompt-workbench.md`: Workbench file processing, editing, stems, mixing, spatial formats, export, per-mode workspace, and visualization extensions.
- `docs/prompts/ui-build-prompt-modules-jobs.md`: module manager, trust, licensing, downloads, hardware, resource governor, orchestration chains, recipes, jobs, packaging, and persistence.
- `docs/platform.md`: the system-specifics and platform-routing contract for Mac, Windows, and Linux, packaging, notifications, tray, versions, and platform handlers.
- `docs/platform-differences.md`: the registry of platform-specific behaviour and adapters.
- `docs/prompts/requirements-index.md`: every requirement ID, its file, and a one-line summary.
- `docs/checklist/00-index.md`: the phased build checklist, resume protocol, and stop blocks for the builder.

If repo seed decisions are available, read `docs/decisions/0000-build-seed.md`. Also read proposed decisions under `docs/decisions/`, especially entries named `v7-*`. Record new choices there and mark proposed defaults `[ASSUMPTION]`. No checked-in seed is assumed to exist.

## Which files to read for each type of task

| Task type | Read first | Then read |
|---|---|---|
| Any UI build work | `docs/prompts/core/working-rules-and-scope.md` | `docs/prompts/requirements-index.md`, then only the files the current checklist phase names |
| Process model, service lifecycle, Close Window, Stop Audio, Quit Everything | `docs/prompts/core/process-protocol-and-service.md` | `docs/prompts/core/safety-faults-and-global-panic.md` for safety routes |
| IPC, protocol schemas, bounded telemetry | `docs/prompts/core/process-protocol-and-service.md` | `docs/protocol/` as built |
| Mock service, replay, framework choice, performance budgets | `docs/prompts/core/mock-framework-and-performance.md` | `docs/prompts/core/visualizers-motion-tokens-and-harness.md` for harness budgets |
| Visual direction, anti-generic rules, review gates, the Core | `docs/prompts/core/visual-direction-and-review-gates.md` | `docs/prompts/core/visualizers-motion-tokens-and-harness.md` |
| Shell, modes, top bar, docks, settings, palette | `docs/prompts/core/shell-layout-and-authority.md` | `docs/prompts/ui-build-prompt-live.md` section L10 for the Live layout |
| Docking, workspaces, layout commands | `docs/prompts/core/shell-layout-and-authority.md` | `docs/prompts/core/visualizers-motion-tokens-and-harness.md` for motion and harness checks |
| Fabian autonomy, authority, undo, explanations | `docs/prompts/core/shell-layout-and-authority.md` | `docs/prompts/ui-build-prompt-live.md` sections L2 and L3, and `docs/prompts/ui-build-prompt-workbench.md` section W6 |
| Notifications and activity timeline | `docs/prompts/core/shell-layout-and-authority.md` | `docs/prompts/core/visualizers-motion-tokens-and-harness.md` for storm scenarios |
| Visualizers, motion, tokens, frame harness | `docs/prompts/core/visualizers-motion-tokens-and-harness.md` | `docs/prompts/ui-build-prompt-live.md` section L7 and `docs/prompts/ui-build-prompt-workbench.md` section W7 |
| Global Panic, safe mode, faults, device changes | `docs/prompts/core/safety-faults-and-global-panic.md` | `docs/decisions/v7-global-panic.md` |
| First run, session, memory, privacy, diagnostics, network policy | `docs/prompts/core/first-run-persistence-and-privacy.md` | `docs/decisions/v7-network-telemetry-and-diagnostics.md` and `docs/decisions/v7-session-workspace-and-memory-ownership.md` |
| Platform routing, packaging differences, accessibility | `docs/prompts/core/platform-and-accessibility.md` | `docs/platform.md` and `docs/platform-differences.md` |
| Live processing, Genesis, Ursula, baking, A/B, calibration | `docs/prompts/ui-build-prompt-live.md` | `docs/prompts/core/safety-faults-and-global-panic.md`, `docs/prompts/core/first-run-persistence-and-privacy.md` |
| Workbench files, stems, spatial, formats, export | `docs/prompts/ui-build-prompt-workbench.md` | `docs/prompts/ui-build-prompt-modules-jobs.md` for jobs and resources |
| Modules, trust, downloads, hardware, resource governor, jobs, checkpoint and resume | `docs/prompts/ui-build-prompt-modules-jobs.md` | `docs/prompts/core/safety-faults-and-global-panic.md` for Live priority and `docs/decisions/v7-job-ownership-and-lifecycle.md` |
| Scope cuts, phasing, milestone reports, definition of done | `docs/prompts/core/phasing-documentation-and-done.md` | `docs/prompts/ui-build-prompt-modules-jobs.md` section M7 for the conflict review checklist |
| Suggested additions | `docs/prompts/ui-build-prompt-modules-jobs.md` section M8 | Do not build them unless the owner accepts them |

## How the split maps to the old sections

- Working rules and scope: former sections 0 and 1 in `docs/prompts/core/working-rules-and-scope.md`.
- Process, protocol, and service lifecycle: former sections 2 and 3 in `docs/prompts/core/process-protocol-and-service.md`.
- Mock, framework, and performance budgets: former sections 4 and 5 in `docs/prompts/core/mock-framework-and-performance.md`.
- Visual direction and review gates: former section 6 in `docs/prompts/core/visual-direction-and-review-gates.md`.
- Shell, layout, Fabian authority, and notifications: former sections 7, 8, 9, and 10 in `docs/prompts/core/shell-layout-and-authority.md`.
- Visualizers, motion, tokens, and harness: former section 11 in `docs/prompts/core/visualizers-motion-tokens-and-harness.md`.
- Safety, faults, Global Panic, and safe mode: former section 12 in `docs/prompts/core/safety-faults-and-global-panic.md`.
- First run, persistence, memory, ownership, and privacy: former section 13 in `docs/prompts/core/first-run-persistence-and-privacy.md`.
- Cross-platform behaviour and accessibility: former section 14 in `docs/prompts/core/platform-and-accessibility.md`.
- Deferred scope, phasing, documentation, and done: former sections 15, 16, 17, and 18 in `docs/prompts/core/phasing-documentation-and-done.md`.
