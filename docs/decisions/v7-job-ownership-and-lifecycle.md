# V7 Job Ownership And Lifecycle

Status: Proposed
Date: 2026-12-11
Tag: [ASSUMPTION]

## Context

Orchestration jobs can outlive renderer and window. Scope requires explicit Close Window, Stop Audio, Quit Everything handling. Existing `[ASSUMPTION]` says no multi-session profiles, not job ownership.

## Decision

**Default `[ASSUMPTION]`: service-owned jobs.** Background service owns queue, running jobs, per-step and per-file and history and checkpoint and cache and recipe and output and resource reservation and version. Jobs survive window close, mode switch, renderer restart, Fabian pause. If backend can't persist and run headless and detach and reattach, UI states what pauses and offers cancel and checkpointing at completed step boundaries and keep window and recover; session-owned jobs aren't assumed. One active Live microphone session `[ASSUMPTION]`; Workbench multi-file jobs aren't multiple Live sessions; multi-session profiles deferred.

### Step-level resume

Jobs resume at step boundaries only. A step interrupted while running restarts from the beginning of that step. A module's manifest may declare `finerResumeSupport`, default `none` `[ASSUMPTION]`; UI offers finer resume only for modules that declare it. Checkpointing preserves completed-step outputs at completed step boundaries; partial inference isn't checkpointed.

When user closes or quits with running jobs, UI says honestly which currently running steps will restart from beginning, which completed steps won't restart, which not-yet-started steps remain queued, cancel, or require restart according user choice.

### Lifecycle

- **Close Window:** no silent cancel and no silent continue. Live choice stays. Workbench choice: keep service-owned jobs running and cancel and cancel closing. Before closing with running jobs UI states which currently running steps restart. Tray and resource and capture and jobs state visible.
- **Stop Audio:** Live only; no Workbench cancellation.
- **Quit Everything:** list jobs and outputs; cancel queued and request safe cancellation and preserve completed outputs and preserve completed-step checkpoints and stop modules and Fabian and engine and service. Default `[ASSUMPTION]` cancel after confirmation. Checkpointing and resume if engine and module checkpoint and restore and verification contract permits and user chooses; otherwise cancel and recover and explain. No automatic resume unless separately permitted and source and recipe and output and version and checkpoint revalidated and stale commands rejected. Currently running steps restart from beginning. Fabian Pause doesn't implicitly pause independently started jobs.
- Reconnect restores snapshot and sequenced events and reconciliation and no duplicate and no stale replay and transaction outcome `unknown`.

## Conflicts checked

ServiceLifecycle; Close Window; Stop Audio; Quit Everything; tray; session and memory ownership; reconnect; restart; cancellation; checkpoint; renderer and Fabian and service failure; no hidden background and no multi-session.

## Consequences

Backend and UI can't assume job ownership; service can't silently abandon.
