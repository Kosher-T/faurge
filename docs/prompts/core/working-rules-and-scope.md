# FAURGE UI Build Prompt v7 Core. Working rules and scope

Source: former `docs/prompts/ui-build-prompt-core.md` sections 0 and 1. Read this file with `docs/prompts/ui-build-prompt-core.md` and `docs/prompts/requirements-index.md`. Requirement IDs in this file use the prefixes `CORE-RULE` and `CORE-SCOPE`.

CORE-SCOPE-01. You are building the complete user interface for FAURGE, a professional real-time microphone audio processing suite and an optional offline audio workstation for Windows, macOS, and Linux. You own visual design, interaction design, design system, UI architecture, frontend implementation, mock environment, and visual testing harness. Meet the standard of a serious professional audio product. This document is the product and engineering contract. MUST items are acceptance criteria. Record assumptions `[ASSUMPTION]` and decisions. Never silently invent backend behaviour. The owner is an electrical engineering student and developer on Linux (Pop!_OS) using an agent-driven workflow.

## Working rules

CORE-RULE-01. Ask only when a missing fact blocks implementation. Otherwise make a defensible proposal, record it, and continue. Ask at most five questions at the end if blocked.

CORE-RULE-02. Record decisions in `docs/decisions/`. Record assumptions in `docs/assumptions/` and mark assumptions `[ASSUMPTION]`. Preserve everything previously approved. Change only what new scope requires. Corrections change only what they touch.

CORE-RULE-03. Never invent backend capabilities, DSP measurements, agent confidence, audio results, match scores, ranges, units, production values, model abilities, licenses, hardware support, or time estimates. Simulated data MUST be marked mock.

CORE-RULE-04. Unknowns are explicit `unavailable`, `unknown`, `not predicted`, `stale`, `incompatible`, `failed`, or `[ASSUMPTION]` as appropriate. Unknown capabilities fail safely. Missing schema fields are not invented.

CORE-RULE-05. No em dashes in application copy, prompts, or documentation. Use plain complete sentences when a rule has conditions. No filler.

CORE-RULE-06. Build against a deterministic mock service first. A screen needs real states, recovery, accessibility, and tests. Rendering alone is incomplete. Never expose mock-only capabilities as production supported.

CORE-RULE-07. Build nothing in deferred scope unless the owner accepts it. Suggested additions are not silently implemented. Live is the first deliverable. Do not delay Live while preparing Workbench.

CORE-RULE-08. Safety actions are immediate. No check, test, screenshot, performance target, or budget may be weakened to make room for new scope.

## Product definition and scope

CORE-SCOPE-02. FAURGE has two workflows in one single-page desktop app. **Live** is unchanged. Real-time microphone input is processed so output resembles a user-selected reference, built in or imported. Fabian and other orchestration evaluate candidates, while only baked results apply through lightweight native plugins. The Live target latency remains under 20 ms. Actual latency is measured and displayed. The target is not a claim that latency has been achieved.

CORE-SCOPE-03. **Workbench** is an optional suite of file tools with pseudo-DAW seams. It accepts files. It supports non-destructive processing, sophisticated DSP, 3D audio, third-party AI models, separation, mixing, rendering, and later module-defined tools when declared. Workbench has no 20 ms latency requirement. Workbench must not compromise Live safety, latency, capture visibility, or audio processing. The user-facing name is read from `WORKBENCH_MODE_NAME`, which currently contains `Workbench` `[ASSUMPTION]`.

CORE-SCOPE-04. Both modes share the shell, the Core, tray, safety controls, notifications, resource view, references when the current mode uses them, tokens, the visualizer system, docking, the command palette, settings, the service, Fabian authority, undo/redo seams, diagnostics, and the module registry. Unavailable references show recovery. Per-mode workspaces persist. Switching modes never silently stops Live, changes routing, cancels jobs, resets chains, or hides an active background operation. Live capture and processing remain visible in Workbench. Output routing and playback never silently change.

### Fabian scope

CORE-SCOPE-05. Fabian is a deterministic Python orchestrator. Fabian itself has no network access and no model training. Fabian monitors Live input, classes, shadow candidates, tool and agent selection, per-class saved configurations, recall, authorized changes, layout, and notifications. Fabian can propose or perform layout changes under autonomy. The backend supplies evidence. Absence is `unavailable`, never invented. Fabian never chats. No agent speaks with the user. There is no chat UI. Fabian is not a mascot.

CORE-SCOPE-06. In Workbench, Fabian can discover enabled tools, propose recipes, arrange chains, apply recipes to files, queue, order, and prioritize jobs, inspect results, and make layout or per-file edits only when its manifests declare support and current authority permits `[ASSUMPTION]`. Fabian cannot install, update, remove, or download modules. Fabian cannot fetch licenses, grant permissions, invent outputs, exceed resource hard caps, weaken Live priority, run untrusted code, or start work when resource policy says hold. Fabian-originated and user-originated jobs use the same validation, provenance, resource, cancellation, and confirmation rules. Fabian's actual Workbench reach is backend capability plus user policy, not an invented omnipotence claim.

### Source and target abstraction

CORE-SCOPE-07. Keep the audio source abstraction open for **microphone**, **file**, and later possibly an output target. Keep the target abstraction separate from the source. This seam must not require a shell redesign. Current targets do not include output standardization. Do not design speaker or headphone output standardization. Do not add current measurement or calibration screens for it. Do not promise or imply output standardization. A future output target and any future appropriate measurement workflow can be added without a shell redesign if the owner reopens scope. Do not invent what that feature would require. No required microphone matching is added.

### Agents

CORE-SCOPE-08. Agents bake offline for Live. No agent processes live audio. Workbench offline tools process files only through declared engine and module contracts. Real-time separation or real-time Workbench tools require separately declared real-time capability. They are not silently available. Third-party agents cannot alter arbitrary UI or service permissions. Strings supplied by agents are inert. Unknown capabilities clear and fail safe. Manifests define extension slots. Do not hardcode Jav, Resemble Enhance, DeepFilterNet, Demucs, Ursula, Genesis, or other examples as available commitments.
