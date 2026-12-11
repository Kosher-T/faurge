# Phase 06. Docking, workspaces, and notifications

## Goal

Build docking, per-mode workspaces, Fabian layout authority, notifications, the command palette, and settings. The builder stops for owner approval at Gate 4.

## Read first

Read `docs/prompts/core/shell-layout-and-authority.md` (CORE-SHELL-06, CORE-SHELL-07, CORE-DOCK-01 to CORE-DOCK-04, CORE-FAB-01 to CORE-FAB-03, CORE-NOTIF-01 to CORE-NOTIF-03) and `docs/prompts/core/visual-direction-and-review-gates.md` (CORE-VIS-17). Read the Gate 3 decision recorded in the progress file. Do not start this phase until Gate 3 is approved.

## Regression step

Run `git status`. Then run every Phase 01 to Phase 05 check command recorded in the progress file, including the frame harness core scenario. The expected result is exit code 0 from each command. A failing result is any earlier failure, and the builder fixes it before building docking.

## Items

### P06-01. Build the panel operations and layout command API

Do this: Support add, remove, drag, split, tab, resize, collapse rail, float in app, lock, maximize, restore, and inspect through the commands `move`, `split`, `tab`, `float`, `dock`, `resize`, `collapse`, `lock`, `maximize`, `switch_workspace`, and `restore_previous`, each with actor, validation, atomic outcome, and layout-history entry.
Implements: CORE-DOCK-01, CORE-DOCK-02.
Check: Run `npm run harness -- --scenario docking-operations`. The expected result is `PASS docking-operations` with one history entry per accepted command. A failing result is a partial layout change, a missing history entry, or a command with no keyboard equivalent.
Evidence: `docs/progress/evidence/phase-06/P06-01.md`.

### P06-02. Handle invalid drops, Escape, and interrupted drags

Do this: Handle rejection, cancellation, invalid drop, minimum size, tab overflow, Escape, focus restoration, and interrupted drag with snap guides, a ghost preview, and FLIP.
Implements: CORE-DOCK-03.
Check: Run `npm run harness -- --scenario docking-invalid-and-interrupted`. The expected result is `PASS docking-invalid-and-interrupted` with the pre-drag layout restored after each case. A failing result is a lost panel, lost focus, or a layout that differs from the pre-drag snapshot.
Evidence: `docs/progress/evidence/phase-06/P06-02.md`.

### P06-03. Persist per-mode workspaces with safe recovery

Do this: Persist Live and Workbench workspaces separately with `mode`, `workspace_id`, actor, source, target, panel state, selection, scroll, undo context, and applicable filters, migrate old schemas, and recover safely from a corrupt workspace record.
Implements: CORE-DOCK-01, CORE-SHELL-04.
Check: Run `npm test -- workspace-persistence`. The expected result is passing tests for save, reload, migration, and corrupt-record quarantine. A failing result is a panel that moves after reload, a silent overwrite, or a crash on the corrupt fixture.
Evidence: `docs/progress/evidence/phase-06/P06-03.md`.

### P06-04. Enforce Fabian layout authority limits

Do this: Queue Fabian layout conflicts until safe or reject them with an explanation, show a rendered preview before structural approval, and never let Fabian move a panel under the pointer, during a drag, while a control in the panel is focused, a locked panel, or the Core.
Implements: CORE-DOCK-04, CORE-FAB-01, CORE-FAB-02.
Check: Run `npm run harness -- --scenario fabian-layout-limits`. The expected result is `PASS fabian-layout-limits` with each prohibited move rejected and explained in the log. A failing result is any prohibited move applied, a missing preview, or user input losing priority in the event log.
Evidence: `docs/progress/evidence/phase-06/P06-04.md`.

### P06-05. Implement autonomy profiles, authority states, and takeover

Do this: Implement per-class Off, Suggest, and Auto with a top profile and per-class overrides, User, Fabian, and Agent Proposed authority, visible transition notices, and immediate user takeover that cancels a transition and restores User authority.
Implements: CORE-FAB-01, CORE-FAB-02.
Check: Run `npm test -- fabian-autonomy-mock`. The expected result is passing tests for monitored-only Off behaviour, Apply and Dismiss in Suggest, blocked Auto without confidence evidence, and takeover during a transition. A failing result is an Auto change without evidence, a locked control changed by Fabian, or a takeover that needs a Settings visit.
Evidence: `docs/progress/evidence/phase-06/P06-05.md`.

### P06-06. Implement autonomous logging, Why, undo, and redo seams

Do this: Log actor, time, trigger, target, before and after, class, evidence, confidence or `unavailable`, shadow result, and rollback, provide Why with trigger, evidence, alternatives, limitations, and rollback, and support one-click undo and redo where the mock contract supports it.
Implements: CORE-FAB-03.
Check: Run `npm test -- fabian-log-and-undo`. The expected result is passing tests that prove one undo restores the prior mock value and one redo reapplies it. A failing result is a missing log field, an undo that changes an unrelated control, or a downloadable executable run in one unreviewed step.
Evidence: `docs/progress/evidence/phase-06/P06-06.md`.

### P06-07. Build notifications, the timeline, and storm handling

Do this: Implement info, suggestion, action taken, warning, and fault levels with defined color, icon, priority, screen-reader treatment, and dismissal, keep faults in history until acknowledged or resolved, cap the toast stack, collapse excess into a counter, and keep 50 notifications in one second testable.
Implements: CORE-NOTIF-01, CORE-NOTIF-02, CORE-NOTIF-03.
Check: Run `npm run harness -- --scenario notifications-storm`. The expected result is `PASS notifications-storm` with no focus theft, no erased fault history, and capacity held at 10,000 `[ASSUMPTION]`. A failing result is a stolen focus event, a dismissed fault erased from history, or a crash during the storm.
Evidence: `docs/progress/evidence/phase-06/P06-07.md`.

### P06-08. Build the command palette and settings workspace

Do this: Build the remappable keyboard-complete palette across modes, commands, panels, references, tools, modules, recipes, files, settings, workspaces, shortcuts, recent items, and jobs, keep `Quit Everything`, `restore_previous`, Stop Audio, Bypass All, Mute Output, and Fabian Pause always available, and build the non-modal settings workspace with the Module Manager as its own workspace.
Implements: CORE-SHELL-06, CORE-SHELL-07.
Check: Run `npm run harness -- --scenario palette-and-settings`. The expected result is `PASS palette-and-settings` with every always-available command reachable by keyboard in both modes. A failing result is an unreachable safety command, a Fabian-hidden user command, or a modal-only settings surface.
Evidence: `docs/progress/evidence/phase-06/P06-08.md`.

### P06-09. Capture the Gate 4 review package

Do this: Capture the docking shell before and after a drag, a split, a tabbed group, a floated panel, a locked panel, a restored layout, the palette, settings, and the notification timeline.
Implements: CORE-VIS-17.
Check: Run `ls docs/design-reviews/gate-4`. The expected result is exit code 0 with one named screenshot per listed view. A failing result is a missing view or a before-and-after pair from different builds.
Evidence: `docs/progress/evidence/phase-06/P06-09.md`.

## Artifacts

Produce the runnable docking build, the workspace persistence tests, the notification storm evidence, the Gate 4 package, and a build identity file at `docs/progress/evidence/phase-06/build-identity.md`.

## Owner review. Gate 4

The builder stops for owner approval at Gate 4. The owner reviews these exact artifacts in `docs/design-reviews/gate-4/`: the before-drag screenshot, the after-drag screenshot, the split screenshot, the tabbed-group screenshot, the floated-panel screenshot, the locked-panel screenshot, the restored-layout screenshot, the palette screenshot, the settings screenshot, and the timeline screenshot. The builder records what it sees in each screenshot in the P06-09 evidence file. If the builder cannot view images, the evidence file says so and the owner gate carries the visual judgment.

## Stop block

First, update `docs/progress/ui-build-progress.md` with what was completed, what evidence exists, decisions made, open issues, anything BLOCKED, the Gate 4 status, and the exact first action after owner approval. Second, leave the working tree in a clean state that shows only intended changes, and say so. Third, print this message and then stop all work: "PHASE 6 COMPLETE. I will not continue until you run /compact and tell me to continue."
