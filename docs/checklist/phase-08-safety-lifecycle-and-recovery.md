# Phase 08. Safety, lifecycle, and recovery

## Goal

Prove the safety actions, Global Panic, safe mode, Close Window, Stop Audio, Quit Everything, device-change protection, fault handling, and diagnostic export against the mock engine. Every safety-critical check in this phase includes a negative control.

## Read first

Read `docs/prompts/core/safety-faults-and-global-panic.md` (CORE-SAFE-01 to CORE-SAFE-08), `docs/prompts/core/process-protocol-and-service.md` (CORE-PROC-01 to CORE-PROC-07), `docs/prompts/ui-build-prompt-live.md` (LIVE-04, LIVE-23 to LIVE-28), `docs/decisions/v7-global-panic.md`, and the OWNER-DECIDES items in `docs/prompts/restructure-changelog.md`. Do not guess the OWNER-DECIDES items. Record them as BLOCKED inputs if the owner has not decided them.

## Regression step

Run `git status`. Then run every Phase 01 to Phase 07 check command recorded in the progress file, including the Live session and bake scenarios. The expected result is exit code 0 from each command. A failing result is any earlier failure, and the builder fixes it before safety work.

## Items

### P08-01. Implement the always-available safety actions

Do this: Keep Global Panic, Bypass All, Mute Output, Stop Audio, and Fabian Pause available in both modes with Bypass All passing unprocessed microphone audio onward, Mute Output not stopping capture, Stop Audio requesting engine-confirmed Live shutdown, and Fabian Pause not stopping capture.
Implements: CORE-SAFE-01, LIVE-04.
Check: Run `npm run harness -- --scenario safety-actions-distinct`. The expected result is `PASS safety-actions-distinct` with a distinct confirmed engine effect per action. A failing result is Bypass treated as Mute, Stop Audio treated as Bypass, or any action with no confirmation state shown.
Evidence: `docs/progress/evidence/phase-08/P08-01.md`.

### P08-02. Implement reversible Global Panic with per-command confirmation

Do this: Send Mute Output, Bypass All, and Fabian Pause together on invocation, read prior confirmed states first, reverse only on explicit user action by requesting restoration per command, show an item as restored only when the engine confirms that item, report per-command confirmation, failure, and known safe state, and never send Stop Audio or silently start or stop the microphone, stop or start audio, or cancel or resume Workbench jobs.
Implements: CORE-SAFE-02.
Check: Run `npm run harness -- --scenario global-panic-reversible`. The expected result is `PASS global-panic-reversible` with three confirmed commands, an explicit reverse, and restored items shown only after per-item confirmation. A failing result is a fourth Stop Audio command, an automatic reverse, a restored display before confirmation, or a missing per-command report.
Evidence: `docs/progress/evidence/phase-08/P08-02.md`.

### P08-03. Negative control. Prove Global Panic works with a frozen renderer

Do this: Freeze and then terminate the renderer process, invoke Global Panic from the tray route, and prove that the native main, service, and engine path still records the timestamp, trigger source, commands, per-command results, prior state, resulting state, and failure fields without renderer processing, response, animation, focus, or event loop.
Implements: CORE-SAFE-04, CORE-HARN-02.
Check: Run `npm run harness -- --scenario global-panic-renderer-frozen`. The expected result is `PASS global-panic-renderer-frozen` with all three commands confirmed while the renderer is dead. A failing result is any `FAIL`, a missing diagnostic record, or confirmation that arrives only after renderer restart. The negative control is the dead renderer itself. If the dispatch path secretly routes through the renderer, this check fails, which proves the check can fail.
Evidence: `docs/progress/evidence/phase-08/P08-03.md`.

### P08-04. Cover Global Panic triggers and OS-wide honesty

Do this: Reach Global Panic from the window, tray menu, application menu, command palette, in-app shortcut, hidden window, and OS-wide shortcut when the OS adapter registers it, and display `os_wide_shortcut_active`, `os_wide_shortcut_unavailable`, `os_wide_shortcut_disabled`, `os_wide_shortcut_failed`, `os_wide_shortcut_unknown`, or `os_wide_shortcut_not_registered` with reason and recovery when registration is not active.
Implements: CORE-SAFE-03, CORE-SAFE-04.
Check: Run `npm run harness -- --scenario global-panic-triggers`. The expected result is `PASS global-panic-triggers` with one confirmed invocation per route and an honest status string per unavailable route. A failing result is a required OS-wide shortcut, a missing status string, or caller code that branches on OS.
Evidence: `docs/progress/evidence/phase-08/P08-04.md`.

### P08-05. Implement safe mode with a negative restore control

Do this: Enter safe mode bypassed with an explanation after a mock crash and a serious xrun, record the output-mute policy, pause offline work or hold scheduling when policy requires it, never claim Live verification, and restore last-known-good only with a real validated engine snapshot capability.
Implements: CORE-SAFE-06, LIVE-27, LIVE-28.
Check: Run `npm run harness -- --scenario safe-mode-entry`. The expected result is `PASS safe-mode-entry` with the chain shown bypassed and not muted by that fact alone. A failing result is a claimed verification, a simulated production restore, or automatic volume change. The negative control is a restore request without snapshot capability. The expected control result is a bypass-only refusal with a reason. If the app fabricates a restore, the check fails.
Evidence: `docs/progress/evidence/phase-08/P08-05.md`.

### P08-06. Resolve or record the safe mode OWNER-DECIDES item

Do this: Record the owner decision for the safe mode output-mute default, or mark this item BLOCKED with the exact question for the owner, and never guess the default in code.
Implements: CORE-SAFE-06, LIVE-28.
Check: Run `grep -R "OWNER-DECIDES" docs/prompts/core/safety-faults-and-global-panic.md docs/decisions`. The expected result is the recorded owner decision in a decision file, or a BLOCKED line in the progress file that quotes the CORE-SAFE-06 question. A failing result is a hardcoded default with no decision record.
Evidence: `docs/progress/evidence/phase-08/P08-06.md`.

### P08-07. Implement Close Window, Stop Audio, and Quit Everything honesty

Do this: Make Close Window hide or close the interface only with explicit choices for active capture and running jobs, make Stop Audio a Live-only engine-confirmed request, and make Quit Everything stop Live, resolve jobs, stop Fabian, engine, and workers, preserve completed outputs and completed-step checkpoints, state which running steps restart, and never claim FAURGE is off without confirmation.
Implements: CORE-PROC-03, CORE-PROC-04, CORE-PROC-05.
Check: Run `npm run harness -- --scenario close-stop-quit` with MOD-54. The expected result is `PASS close-stop-quit` with a correct restart list before any close or quit. A failing result is a silently killed job, a hidden running step, or an off claim after an unconfirmed shutdown.
Evidence: `docs/progress/evidence/phase-08/P08-07.md`.

### P08-08. Enforce the persistent tray indicator rule

Do this: Require a functioning persistent tray, menu-bar, or status-area indicator before background audio or jobs continue after window close, show explicit microphone and job states in the tooltip and menu, and follow the recorded fallback if the indicator cannot initialize.
Implements: CORE-PROC-06.
Check: Run `npm run harness -- --scenario tray-indicator-rule`. The expected result is `PASS tray-indicator-rule` with background operation blocked when the indicator fixture fails. A failing result is background audio with no indicator, a toast used as a substitute, or a tooltip that omits microphone state. If the OWNER-DECIDES fallback priority is undecided, record that part as BLOCKED with the question.
Evidence: `docs/progress/evidence/phase-08/P08-08.md`.

### P08-09. Build device-change protection and the calibration workspace

Do this: Handle hotplug, loss, replacement, and format, sample-rate, buffer, and route changes with old and new values, engine effect, safe state, and confirmed replacement, and build the input calibration workspace from engine-reported level, headroom, clipping, and device format with informational recommendations only.
Implements: CORE-SAFE-07, LIVE-23, LIVE-24.
Check: Run `npm run harness -- --scenario device-change-protection`. The expected result is `PASS device-change-protection` with no silent switch and no invented automatic gain control. A failing result is a continued-audio claim after device disappearance, an automatic routing change, or a fabricated safe level.
Evidence: `docs/progress/evidence/phase-08/P08-09.md`.

### P08-10. Cover the fault catalogue with honest states

Do this: Trigger each CORE-SAFE-08 fault class in the mock and show explanation, effect on capture, processing, output, and jobs, recovery, diagnostics, microphone state, and output state, with disconnected telemetry never shown as live and stale commands dropped on reconnect.
Implements: CORE-SAFE-08, CORE-SAFE-05.
Check: Run `npm run harness -- --scenario-set faults`. The expected result is `PASS faults` with one evidence line per fault class and no normal claim without verification. A failing result is a missing effect field, a success claim from an unavailable engine, or invented clipping, limiter, loudness, or feedback-risk values.
Evidence: `docs/progress/evidence/phase-08/P08-10.md`.

### P08-11. Build read-only Fabian decision replay

Do this: Provide the isolated read-only replay scrubber for recorded events with missing fields and limitations disclosed, and make replay issue no commands, mutate nothing, reconnect nothing live, change no route, and execute no agent instruction.
Implements: LIVE-25.
Check: Run `npm test -- fabian-replay-readonly`. The expected result is passing tests that prove session state is byte-identical before and after replay. A failing result is any mutated field, any issued command, or included audio samples by default.
Evidence: `docs/progress/evidence/phase-08/P08-11.md`.

### P08-12. Build the diagnostic export with Global Panic events

Do this: Export a user-initiated local diagnostic bundle with category preview, redaction, confirmation, audio and secrets excluded by default, and Global Panic timestamp, trigger, commands, per-command results, prior and resulting state, renderer state, shortcut status, and recovery recorded with no audio and no secrets.
Implements: LIVE-26, CORE-PERS-08.
Check: Run `npm test -- diagnostic-export`. The expected result is passing tests that prove the fixture token and fixture secret never appear in the export. A failing result is any secret string in the export file, a missing Global Panic event, or an export without preview and confirmation records.
Evidence: `docs/progress/evidence/phase-08/P08-12.md`.

## Artifacts

Produce the runnable safety demo build, the Global Panic negative-control evidence, the safe mode evidence, fault evidence, diagnostic export evidence, and a build identity file at `docs/progress/evidence/phase-08/build-identity.md`.

## Owner review

No numbered review gate applies in this phase. The owner receives the safety evidence, including the renderer-frozen Global Panic result, with the stop block message. The builder records what it sees in the safety screenshots in the P08-02 evidence file. If the builder cannot view images, the evidence file says so. Any undecided OWNER-DECIDES item stays BLOCKED and named in the stop message context in the progress file.

## Stop block

First, update `docs/progress/ui-build-progress.md` with what was completed, what evidence exists, decisions made, open issues, anything BLOCKED, and the exact first action of Phase 09. Second, leave the working tree in a clean state that shows only intended changes, and say so. Third, print this message and then stop all work: "PHASE 8 COMPLETE. I will not continue until you run /compact and tell me to continue."
