# FAURGE UI Build Prompt v7. Restructure and clarity change log

This log records the split of `docs/prompts/ui-build-prompt-core.md`, the stable requirement IDs, and every clarity fix made by hand in this pass. The backup of the pre-restructure prompts is at `/tmp/opencode/faurge-prompts-backup-pre-restructure/`. No requirement, number, budget, test, or `[ASSUMPTION]` tag was intentionally dropped. Duplicate nouns in long list sentences were written once where the list named categories, and the `[ASSUMPTION]` count per prompt file was verified after the move.

## Structure change

Before: one long Core file at `docs/prompts/ui-build-prompt-core.md` with sections 0 to 18 and no requirement IDs.

After: `docs/prompts/ui-build-prompt-core.md` is a short index. The requirement text lives in ten files under `docs/prompts/core/`. Every rule starts with a stable ID such as `CORE-SAFE-02`. The Live addendum uses `LIVE-01` to `LIVE-32`. The Workbench addendum uses `WORK-01` to `WORK-32`. The Modules and Jobs addendum uses `MOD-01` to `MOD-90`. The full list is in `docs/prompts/requirements-index.md`.

## Clarity fix 1. Global Panic microphone and audio wording in the Core

Location: `docs/prompts/core/safety-faults-and-global-panic.md`, CORE-SAFE-02.

Before: "Global Panic never silently starts and stops microphone and never silently stops and starts audio and never cancels and resumes Workbench."

After: "Global Panic never silently starts or stops the microphone. Global Panic never silently stops or starts audio. Global Panic never cancels or resumes Workbench jobs."

Reason: The rule prohibits each action separately. "Or" states that prohibition without implying that both actions happen together.

## Clarity fix 2. Global Panic restoration wording in the Core

Location: `docs/prompts/core/safety-faults-and-global-panic.md`, CORE-SAFE-02.

Before: "Reverse requires explicit user action; it restores recorded prior states only after engine confirms restoration of Mute Output, Bypass All, Fabian Pause; UI reports which commands confirmed and which failed and known safe current state."

After: "On reverse, the app requests that the engine restore the recorded prior state for each command. The UI shows an item as restored, and the UI reports that item as confirmed, only when the engine confirms that the item's restored state is now active. For any item the engine does not confirm, the UI reports that item as failed or unknown and reports the known safe current state."

Reason: The before text was circular. The after text says what the UI shows, for which item, and at what moment. It keeps the rule that no item is reported restored without engine confirmation for that item.

## Clarity fix 3. Global Panic capture wording in the decision record

Location: `docs/decisions/v7-global-panic.md`, Context.

Before: "Safety needs one immediate user action that puts risky output and Fabian activity into safe state without stopping and starting capture."

After: "Safety needs one immediate user action that puts risky output and Fabian activity into a safe state without stopping or starting capture."

Reason: The action must do neither. "Or" is the correct joining word.

## Clarity fix 4. Global Panic silent-action wording in the decision record

Location: `docs/decisions/v7-global-panic.md`, Decision.

Before: "Global Panic doesn't silently start and stop microphone and doesn't silently stop and start audio and doesn't cancel and resume Workbench and doesn't alter routing and volume and output restoration beyond Mute Output and Bypass All and Fabian Pause."

After: "Global Panic does not silently start or stop the microphone. Global Panic does not silently stop or start audio. Global Panic does not cancel or resume Workbench jobs. Global Panic does not alter routing, volume, or output restoration beyond Mute Output, Bypass All, and Fabian Pause."

Reason: Each prohibited action is now a complete sentence with "or".

## Clarity fix 5. Global Panic restoration wording in the decision record

Location: `docs/decisions/v7-global-panic.md`, Reversible.

Before: "Reverse restores recorded prior states only after engine confirms restoration of Mute Output and Bypass All and Fabian Pause. Reverse reports which commands engine confirmed and which failed and known safe current state."

After: "On reverse, the app requests that the engine restore the recorded prior state for each command. The UI shows an item as restored, and reports that item as confirmed, only when the engine confirms that the item's restored state is now active. For any item the engine does not confirm, the UI reports that item as failed or unknown and reports the known safe current state. Reverse reports which commands the engine confirmed, which commands failed, and the known safe current state."

Reason: The after text states the display rule per item and removes the circular phrase "confirms restoration".

## Clarity fix 6. Global Panic wording in the conflict review

Location: `docs/decisions/v7-conflict-review.md`, required conflict checklist item 14.

Before: "doesn't send Stop Audio; no silently starts and stops microphone and no silently stops and starts audio and no cancel and resume Workbench. Reports per-command engine confirmation and failure and known safe state. Reverse restores recorded prior Mute Output and Bypass All and Fabian Pause only after engine confirmation. Stop Audio separate."

After: "It does not send Stop Audio. Global Panic does not silently start or stop the microphone. Global Panic does not silently stop or start audio. Global Panic does not cancel or resume Workbench jobs. It reports per-command engine confirmation, per-command failure, and the known safe state. On reverse, the app requests that the engine restore the recorded prior state for each command. The UI shows an item as restored only when the engine confirms that the item's restored state is now active. Stop Audio remains separate."

Reason: This mirrors Clarity fixes 1 and 2 so the decision record and the prompt state the same rule in parseable sentences.

## Clarity fix 7. Close Window silent-action wording in the conflict review

Location: `docs/decisions/v7-conflict-review.md`, required conflict checklist item 11.

Before: "no silently hidden; no silently cancel and no silently continue; choice keep and cancel and cancel closing"

After: "Nothing is silently hidden. The app does not silently cancel jobs, and the app does not silently continue jobs without the user's choice. The user chooses to keep jobs running, cancel jobs, or cancel closing."

Reason: The before text lacked objects and joined two different choices with "and". The after text names the object of each choice.

## Clarity fix 8. Window-close job wording in Modules and Jobs

Location: `docs/prompts/ui-build-prompt-modules-jobs.md`, MOD-53.

Before: "Closing window doesn't cancel and silently kill."

After: "Closing the window does not cancel jobs or silently kill them."

Reason: The sentence now names the jobs and prohibits each silent outcome with "or".

## Clarity fix 9. Close Window choice wording in Modules and Jobs

Location: `docs/prompts/ui-build-prompt-modules-jobs.md`, MOD-54.

Before: "user chooses keep and cancel and cancel closing"

After: "The user chooses to keep jobs running, cancel jobs, or cancel closing."

Reason: The second "cancel" cancels the close action, not the jobs. The after text names each object so the three choices are distinct.

## Clarity fix 10. User takeover wording in Live

Location: `docs/prompts/ui-build-prompt-live.md`, LIVE-07.

Before: "User input during notice and sweep cancels and restores User."

After: "User input during the notice or sweep cancels the transition and restores User authority."

Reason: "And" is correct here because the cancellation and the restoration happen in sequence. The fix names the transition and the authority, and uses "or" for notice versus sweep because either surface can be active.

## Clarity fix 11. Workbench Fabian fallback wording

Location: `docs/prompts/ui-build-prompt-workbench.md`, WORK-26.

Before: "otherwise Suggest and disabled and reason"

After: "Otherwise Fabian shows Suggest, a disabled state, and a reason."

Reason: The fallback is one combined display, so a comma list parses correctly and each noun has its article.

## Search method and sentences left unchanged

All prompt files under `docs/prompts/` and all files under `docs/decisions/` were searched for verb pairs joined by "and" where "or" could change the meaning. The search covered "start and stop", "stop and start", "cancel and resume", "without stopping and starting", and "only after the engine confirms restoration". Remaining "and" joins were read in context by hand. Sequential actions such as "detect and report and show instructions", "pause, throttle, and reduce optional work", and "cancel, recover, and explain" keep "and" because the actions happen in sequence or together. Prohibition lists with a repeated "no" or "does not" keep "and" in comma form because each listed action is prohibited. No script performed any rewrite in this pass.

## OWNER-DECIDES items

OWNER-DECIDES-1. Safe mode output-mute default. Location: CORE-SAFE-06 in `docs/prompts/core/safety-faults-and-global-panic.md` and LIVE-28 in `docs/prompts/ui-build-prompt-live.md`. The documents state that a bypassed chain is not muted output and that the output-mute policy is recorded. They do not state whether safe mode mutes output by default or leaves output following the recorded policy. The builder must not guess. The owner must decide the default, and the decision must be recorded before the safe mode check in the checklist can pass.

OWNER-DECIDES-2. Permission point for the OS-wide Global Panic shortcut. Location: CORE-SAFE-03 in `docs/prompts/core/safety-faults-and-global-panic.md`. The documents require user permission before registration and require first-run explanation of registration status. They do not state when, or in which surface, the app asks for that permission. The owner must decide the permission surface and timing.

OWNER-DECIDES-3. Fallback priority when the persistent tray indicator cannot initialize. Location: CORE-PROC-06 in `docs/prompts/core/process-protocol-and-service.md`. The documents list three fallbacks as alternatives: stop audio and cancel session-owned jobs, stop service-owned jobs if policy requires it, or keep the window open and explain. They do not state a default or a priority order. The owner must decide the default fallback.

## Formatting-only changes with no semantic change

Long noun lists in moved paragraphs were set as comma lists with a final "and" where the original used repeated "and" between every item. Headings became files. Section numbers became requirement IDs. Fragment lines in the Workbench surface list became complete sentences with the same verbs, objects, and conditions. These formatting changes are not listed one by one because they change punctuation only. Every semantic clarity fix above is listed with before and after text.
