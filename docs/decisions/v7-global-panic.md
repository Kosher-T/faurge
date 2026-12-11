# V7 Global Panic

Status: Proposed
Date: 2026-12-11
Tag: [ASSUMPTION]

## Context

Safety needs one immediate user action that puts risky output and Fabian activity into a safe state without stopping or starting capture. Renderer can't be trusted when frozen and overloaded.

## Decision

**Global Panic** in v1 is one reversible action. Invoking it sends **Mute Output**, **Bypass All**, **Fabian Pause** together. Global Panic doesn't send **Stop Audio**. Global Panic does not silently start or stop the microphone. Global Panic does not silently stop or start audio. Global Panic does not cancel or resume Workbench jobs. Global Panic does not alter routing, volume, or output restoration beyond Mute Output, Bypass All, and Fabian Pause. **Stop Audio** remains separate.

**Reversible.** Before invocation app reads currently confirmed output-mute and Bypass All and Fabian-pause states. Reverse requires explicit user action. On reverse, the app requests that the engine restore the recorded prior state for each command. The UI shows an item as restored, and reports that item as confirmed, only when the engine confirms that the item's restored state is now active. For any item the engine does not confirm, the UI reports that item as failed or unknown and reports the known safe current state. Reverse reports which commands the engine confirmed, which commands failed, and the known safe current state. No automatic reverse. No claim restored without confirmation. Invocation reports which commands engine confirmed and which failed and known safe current state. Failure and unknown and disconnected and renderer and service and engine and command and confirmation and recovery logged.

**Trigger.** Global Panic works from window and in-app shortcut and tray menu and application menu and command palette and OS-wide shortcut where OS allows and permission and registration and no conflict and secure desktop and compositor and secure input restrictions permit. OS-wide registration occurs in one platform adapter per layer and per OS and selected once at startup. Callers don't branch on OS. Global Panic works window hidden and renderer frozen and renderer overloaded and renderer crash and renderer disconnected and renderer restart and Live and Workbench and jobs and modules and downloads and rendering and inference and resource pressure.

**Renderer independence.** Native main and service and engine trigger path receives trigger source and sends Mute Output and Bypass All and Fabian Pause independently of renderer event loop and renderer response and renderer animation and renderer focus and renderer process. Renderer only displays result when available. Safety action never waits for animation. OS-wide shortcut and in-app shortcut and tray accelerator and tray menu and app menu and palette routes all call same command. Service restart and renderer restart reconcile actual state and don't replay stale command.

**OS-wide honesty.** OS-wide shortcut can't be required. In-app and tray routes remain. UI displays `os_wide_shortcut_active`, `os_wide_shortcut_unavailable`, `os_wide_shortcut_disabled`, `os_wide_shortcut_failed`, `os_wide_shortcut_unknown`, `os_wide_shortcut_not_registered`, reason and recovery `[ASSUMPTION]`. UI states honestly whether OS-wide shortcut active. Wayland and macOS restrict global shortcuts; Windows restrictions and secure desktop and full-screen and permission and conflict and reserved shortcut and revoked permission and renderer and OS policy and `[ASSUMPTION]`.

**Shortcut configuration.** Shortcut and key binding and app and package and version and packaging and renderer and diagnostic and scenario and test and harness and `[ASSUMPTION]`. Shortcut value reads shared `system-specifics` and per-layer adapter; no caller OS checks. No key binding is claimed active without backend and OS confirmation.

**Diagnostic.** Diagnostic export includes Global Panic timestamp and trigger source and commands and per-command confirmation and per-command failure and prior and resulting and restored state and renderer state and OS-wide shortcut and registration and failure and recovery and `[ASSUMPTION]`; exclude audio and secrets and session tokens and model and output and source and target and private permissions and renderer and `[ASSUMPTION]`.

**First run.** First run explains Global Panic and window and tray and OS-wide availability and in-app and OS-wide and restriction and no microphone change and separate Stop Audio and diagnostic and renderer and `[ASSUMPTION]`.

**Harness.** Frame and state and protocol and renderer and Live and Workbench and diagnostic and recovery and scenario and test and harness covers Global Panic from window and tray and application and palette and in-app and OS-wide and hidden-window and renderer-frozen and renderer-overloaded and renderer-crash and renderer-disconnected and renderer-restart and reversible and per-command confirmation and failure and no microphone and no Stop Audio and OS-wide-unavailable and Wayland and macOS and Windows and renderer and output-mute and Bypass All and Fabian Pause and `[ASSUMPTION]`.
