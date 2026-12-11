# FAURGE UI Build Prompt v7. Requirements index

Every requirement ID in the Core split files and in the Live, Workbench, and Modules and Jobs addenda appears once below with its file and a one-line summary. The checklist in `docs/checklist/` cites these IDs. Suggested additions MOD-73 to MOD-90 are not committed.

## Core. Working rules and scope

File: `docs/prompts/core/working-rules-and-scope.md`

- CORE-RULE-01: Ask only when a missing fact blocks implementation, and ask at most five questions at the end if blocked.
- CORE-RULE-02: Record decisions in `docs/decisions/` and assumptions in `docs/assumptions/` with `[ASSUMPTION]` marks, and preserve approved material.
- CORE-RULE-03: Never invent backend capabilities, measurements, confidence, ranges, units, values, model abilities, licenses, hardware support, or time estimates, and mark simulated data as mock.
- CORE-RULE-04: Show unknowns as `unavailable`, `unknown`, `not predicted`, `stale`, `incompatible`, `failed`, or `[ASSUMPTION]`, and fail safely.
- CORE-RULE-05: Use no em dashes in application copy, prompts, or documentation, and use plain complete sentences for conditional rules.
- CORE-RULE-06: Build against the deterministic mock service first, with real states, recovery, accessibility, and tests.
- CORE-RULE-07: Build nothing in deferred scope unless the owner accepts it, and keep Live as the first deliverable.
- CORE-RULE-08: Keep safety actions immediate, and never weaken a check, test, screenshot, performance target, or budget for new scope.
- CORE-SCOPE-01: The builder owns visual design, interaction design, design system, UI architecture, frontend, mock, and harness for the complete FAURGE interface.
- CORE-SCOPE-02: Live is unchanged real-time microphone processing toward a chosen reference, with a measured latency target under 20 ms.
- CORE-SCOPE-03: Workbench is an optional file-tool suite with pseudo-DAW seams, no 20 ms requirement, and the name key `WORKBENCH_MODE_NAME`.
- CORE-SCOPE-04: Both modes share shell, Core, safety, tokens, docking, palette, settings, service, Fabian authority, diagnostics, and module registry.
- CORE-SCOPE-05: Fabian is a deterministic Python orchestrator with no network, no training, and no chat, and the backend supplies evidence.
- CORE-SCOPE-06: Workbench Fabian acts only within declared manifests and granted authority under the same rules as user jobs.
- CORE-SCOPE-07: Keep source and target abstractions open, separate them, and do not design output standardization.
- CORE-SCOPE-08: Agents bake offline for Live, never process live audio, and extension uses manifests with no hardcoded examples.

## Core. Process, protocol, and service lifecycle

File: `docs/prompts/core/process-protocol-and-service.md`

- CORE-PROC-01: Run at least the engine, Fabian/orchestration services, and UI as separate processes with the UI outside the audio path.
- CORE-PROC-02: Keep background audio and background jobs visible, make capture explicit, and allow no silent routing, volume, mute, or replacement changes.
- CORE-PROC-03: Close Window hides or closes the interface only, with explicit user choices for active capture and running jobs.
- CORE-PROC-04: Stop Audio requests engine-confirmed capture and processing shutdown for Live only, and is distinct from Bypass, Mute, and Fabian Pause.
- CORE-PROC-05: Quit Everything stops Live, resolves jobs safely, stops Fabian, engine, and workers, and never claims off without confirmation.
- CORE-PROC-06: Require a functioning persistent tray or status indicator before background operation continues after close, with the specified menu.
- CORE-PROC-07: Support ServiceLifecycle states, reject stale commands on reconnect, restore snapshot then sequenced events, and prevent duplicate side effects.
- CORE-PROTO-01: Use one v1 local contract over Unix sockets or Windows named pipes with a per-launch token kept out of renderer-accessible storage and logs.
- CORE-PROTO-02: Keep Electron IPC in main behind a narrow typed preload with isolation, no Node integration in the renderer, and no arbitrary service commands from web content.
- CORE-PROTO-03: Validate versioned envelopes and control schemas with acknowledgements, ordering, idempotency, cancellation, backpressure, and resync rules.
- CORE-PROTO-04: Separate bounded telemetry from control, coalesce obsolete frames, drop stale frames, bound queues, and never infer stereo.
- CORE-PROTO-05: Display measured latency parts separately, apply the under 20 ms target to Live only, and never present UI time as audio latency.

## Core. Mock, framework, and performance budgets

File: `docs/prompts/core/mock-framework-and-performance.md`

- CORE-MOCK-01: Simulate Live, Workbench, module, job, failure, and lifecycle scenarios in seeded deterministic mocks with recorded replay that cannot mutate state.
- CORE-PERF-01: Use one codebase for Windows, macOS, and Linux with a small core footprint, and keep Tauri and Qt rejected unless the owner approves a change.
- CORE-PERF-02: Default to Electron, TypeScript, and Vite with Svelte 5 or Solid justified, WebGL2, OffscreenCanvas where supported, token-generated CSS, and no automatic updates.
- CORE-PERF-03: Run the representative spike with two spectra, spectrogram, waveform, 12 animated controls, docking, telemetry, mixer, queue, module manager, and Workbench shell, and measure frame, CPU, memory, and size budgets.
- CORE-PERF-04: Meet the initial core-app budgets tagged `[ASSUMPTION]`, including p95 frame under 8.3 ms at 120 Hz, RSS under 600 MB, and packaged base app under 250 MB.
- CORE-PERF-05: Ship only guaranteed-light Live DSPs and models on a fresh install, reserve Live capacity, and prevent offline jobs from causing Live dropout.

## Core. Visual direction and review gates

File: `docs/prompts/core/visual-direction-and-review-gates.md`

- CORE-VIS-01: The desired feeling is precise, calm, confident, quietly alive, crafted, in control, and looked after, defined by concrete checks.
- CORE-VIS-02: Be precise with units, tabular numerals, stable widths, provenance, explicit stale and fault states, and geometry within 1 px.
- CORE-VIS-03: Be calm with resting idle state, token timings, no measurement-obscuring flash, noise, or glow, and passing reduced motion.
- CORE-VIS-04: Be confident by inventing no match, confidence, health, or success, and by keeping safety reachable and capture and jobs visible.
- CORE-VIS-05: Be quietly alive with press response within one frame, token transitions, capped ambient motion, and immediate safety.
- CORE-VIS-06: Be crafted with generated tokens, documented grid and type and spacing and material, checked contrast and focus, and recorded contact sheets.
- CORE-VIS-07: Keep the user in control with takeover, locks, undo and redo where supported, pause, safety actions, and confirmation for uncertain actions.
- CORE-VIS-08: Be looked after by showing capture, health, resources, jobs, recovery, retained faults, diagnostics, memory, disk, downloads, and module risks.
- CORE-VIS-09: Reject clutter, generic dashboards, mascots, purple-gradient styling, cookie-cutter SaaS layout, and effects without information.
- CORE-VIS-10: Owner visual references guide taste when supplied, absent references are `[ASSUMPTION]`, and measurable requirements always apply.
- CORE-VIS-11: Use no default purple-gradient AI styling or generic SaaS hero or dashboard patterns.
- CORE-VIS-12: Show no fake meter, spectrum, match score, confidence, progress, stem label, processing effect, hardware compatibility, or download percentage.
- CORE-VIS-13: Use no decoration that hides or distorts audio state, selection, source, output, provenance, or errors.
- CORE-VIS-14: Earn every panel with information and action instead of substituting a uniform card grid for a real workflow.
- CORE-VIS-15: Use no novelty that breaks keyboard access, reduced motion, contrast, scaling, layout stability, or Live safety.
- CORE-VIS-16: Keep safety and the current effect visible during progressive disclosure, and never remove required truthful states.
- CORE-VIS-17: Stop for owner approval at Gates 1 to 5 with screenshots or clips, evidence, a recommendation, and open taste questions.
- CORE-VIS-18: Present two distinct design directions within limits of two directions, two refinements, and six hours or one workday, then record the decision.
- CORE-VIS-19: The Core is persistent nondockable top-level chrome with defined states, honest `Matched` evidence, and safety controls reachable in both modes.

## Core. Shell, layout, Fabian authority, and notifications

File: `docs/prompts/core/shell-layout-and-authority.md`

- CORE-SHELL-01: Use one shell with two modes and keep the full default workspace in the Live addendum.
- CORE-SHELL-02: Switch modes from the persistent top bar with `Cmd/Ctrl+1` and `Cmd/Ctrl+2` `[ASSUMPTION]` without resetting panels or hiding Live safety.
- CORE-SHELL-03: Show Core, mode, autonomy, notifications, resources, health, palette, Fabian pause, safety, and Global Panic in the top bar, with mode-specific additions.
- CORE-SHELL-04: Place library and chain or recipe left, primary source and result centre, Fabian and tools right, and meters or jobs at the bottom.
- CORE-SHELL-05: Show a designed Workbench empty state on a fresh Live-only install with Module Manager, verified local import, offline install, and return to Live.
- CORE-SHELL-06: Provide a remappable keyboard-complete command palette across modes and content, with Quit Everything and safety commands always available.
- CORE-SHELL-07: Provide a non-modal settings workspace and the Module Manager as its own reachable workspace.
- CORE-SHELL-08: Support full layout at 1280x720 and above, 4K and ultrawide displays, scaling, compact collapse of secondary regions first, and dark as default.
- CORE-DOCK-01: Support add, remove, drag, split, tab, resize, collapse, float in app, lock, maximize, restore, and inspect with versioned serializable per-mode workspaces.
- CORE-DOCK-02: Use one layout command API with actor, validation, atomic outcome, and layout-history entry for user and Fabian commands.
- CORE-DOCK-03: Handle invalid drop, Escape, interrupted drag, focus restoration, snap guides, ghost preview, FLIP, and a history limit of 20 `[ASSUMPTION]`.
- CORE-DOCK-04: Let Fabian queue or preview-safe layout changes only, never move focused, dragged, locked, or Core panels, and never outrank user layout interaction.
- CORE-FAB-01: Apply per-class Off, Suggest, and Auto autonomy with declared bounds, evidence, confidence, safety, locks, cooldowns, and revocable authority.
- CORE-FAB-02: Keep User, Fabian, and Agent Proposed authority explicit, give transitions a visible notice, and restore User on user input during the transition.
- CORE-FAB-03: Log autonomous actions with evidence and rollback, support one-click undo and redo where supported, preserve originals, and ban unreviewed download-and-run steps.
- CORE-NOTIF-01: Use five notification levels with defined color, icon, priority, screen-reader treatment, and dismissal, and never auto-dismiss faults.
- CORE-NOTIF-02: Notify on job, module, download, resource, disk, license, checkpoint, migration, format, and recovery events without implying unconfirmed success.
- CORE-NOTIF-03: Keep toasts focus-safe and capped, persist the timeline, support filters and actions and JSON export, and hold capacity 10,000 `[ASSUMPTION]`.

## Core. Visualizers, motion, tokens, and harness

File: `docs/prompts/core/visualizers-motion-tokens-and-harness.md`

- CORE-VIZ-01: Reuse the Live visualizer system in Workbench with separate interpretation, geometry, styling, and rendering, actual channels, documented provenance, and no fabricated data.
- CORE-MOTION-01: Give every user-visible state change token-timed feedback within the specified millisecond ranges, with safety immediate and reduced motion preserving information.
- CORE-TOK-01: Generate all styling from one W3C token source with semantic names, documented precedence, Comfortable and Compact densities, and enforced token checks.
- CORE-HARN-01: Capture frame-by-frame transitions at 30, 60, and 120 fps with contact sheets, easing comparison, maximum deviation, and regression detection.
- CORE-HARN-02: Cover all listed original and added harness scenarios, including Global Panic routes, renderer faults, storms, docking, jobs, modules, and resource pressure.
- CORE-HARN-03: Measure reference-high, reference-low, and Pop!_OS hardware, prove renderer and Workbench failures do not block Live, and keep baselines in `docs/harness/`.

## Core. Safety, faults, Global Panic, and safe mode

File: `docs/prompts/core/safety-faults-and-global-panic.md`

- CORE-SAFE-01: Keep Global Panic, Bypass All, Mute Output, Stop Audio, and Fabian Pause always available with distinct effects and engine-confirmed results.
- CORE-SAFE-02: Global Panic reversibly sends Mute Output, Bypass All, and Fabian Pause together, never Stop Audio, and reports confirmed state only after per-command engine confirmation.
- CORE-SAFE-03: Reach Global Panic from window, tray, application menu, palette, in-app shortcut, hidden window, and conditional OS-wide shortcut in both modes.
- CORE-SAFE-04: Dispatch Global Panic through native main, service, and engine independently of the renderer, log per-command results, and report OS-wide shortcut status honestly.
- CORE-SAFE-05: Show clipping, true peak, limiter, loudness ceiling, and feedback-risk values only when the engine supplies them, with no frontend limiter or invented safe levels.
- CORE-SAFE-06: Start safe mode bypassed after a crash or serious xrun, explain it, never claim verification, and restore last-known-good only with a real validated engine capability.
- CORE-SAFE-07: Protect device changes with old and new values, effect, and safe state, confirmation, and no automatic gain, routing, or volume correction.
- CORE-SAFE-08: Explain every listed fault with effect, recovery, diagnostics, microphone state, and output state, and make no normal claim without verification.

## Core. First run, persistence, memory, ownership, and privacy

File: `docs/prompts/core/first-run-persistence-and-privacy.md`

- CORE-PERS-01: Run at most six skippable Live first-run steps, require explicit capture consent or a remembered choice, and explain background operation and Global Panic.
- CORE-PERS-02: Persist per-mode sessions with autosave, versioning, migration, crash recovery, single-writer rules, and clear service and UI ownership.
- CORE-PERS-03: Retain Fabian per-class memory and history, show the read-only v1 Live Memory panel, and keep memory reset separate from session reset.
- CORE-PERS-04: Store references and Workbench originals per user with license metadata, preserve originals, use stable IDs, and show recovery without silent replacement.
- CORE-PERS-05: Use no network for real-time Live processing, and use file-work network only for user-picked downloadable requirements with no per-dependency choice after confirmation.
- CORE-PERS-06: Allow no automatic updates or automatic update checks in v1, and permit explicit user-approved updates only when the owner keeps them and the backend supports them.
- CORE-PERS-07: Keep secrets, tokens, raw audio, and private data out of logs, telemetry, URLs, diagnostics, update checks, and module requests unless required, permitted, redacted, previewed, and confirmed.
- CORE-PERS-08: Make diagnostic export local, user-initiated, previewed, confirmed, and redacted, with audio excluded by default and Global Panic events recorded without audio or secrets.

## Core. Platform and accessibility

File: `docs/prompts/core/platform-and-accessibility.md`

- CORE-PLAT-01: Share one UI across macOS, Windows, and Linux with native behaviour where needed, documented tray support, and no invented package names.
- CORE-PLAT-02: Use one generated shared platform configuration in `src/platform/system-specifics.ts` `[ASSUMPTION]` as the single source of truth.
- CORE-PLAT-03: Make plain platform values readable across shell, service, engine, renderer, packaging, test, and diagnostic code, and reject invalid combinations safely.
- CORE-PLAT-04: Read the second-mode display name from the single `WORKBENCH_MODE_NAME` key, currently `Workbench` `[ASSUMPTION]`, without renaming files or internal keys.
- CORE-PLAT-05: Route all OS-specific behaviour through adapters so callers never branch on OS.
- CORE-PLAT-06: Provide one adapter per layer with identical method names on `mac`, `windows`, and `linux`, selected once at startup.
- CORE-PLAT-07: Route UI shell platform operations through `src/platform/platform-routing.ts` `[ASSUMPTION]` with the specified handlers and dispatch pattern.
- CORE-PLAT-08: Use one folder per layer only if an adapter grows too large, and keep `docs/platform-differences.md` as the registry either way.
- CORE-PLAT-09: Build macOS, Windows, and Linux versions from one codebase by changing shared values and selecting the adapter, without rewriting components or layers.
- CORE-PLAT-10: Keep unabsorbable differences such as signing, notarization, permissions, tray behaviour, shortcuts, audio backends, and packaging in adapters and the registry.
- CORE-PLAT-11: Run shared contract tests over all three OS bodies, the dispatcher, shared values, and generated packaging and runtime behaviour.
- CORE-A11Y-01: Meet WCAG 2.2 AA with full keyboard access, visible focus, labels, roles, values, 200% text scaling, reduced motion, and tested screen-reader support.

## Core. Phasing, documentation, and done

File: `docs/prompts/core/phasing-documentation-and-done.md`

- CORE-PHASE-01: Defer the listed scope unless the owner promotes it, implement no suggested addition silently, and never weaken delivered-scope tests for deferred items.
- CORE-PHASE-02: Build Live first in the specified 15-step order, including shell, Core, safety, service, protocol, mock, Live processing, and recovery before Workbench.
- CORE-PHASE-03: Design Workbench and Modules now and build them later in the specified order without blocking Live.
- CORE-PHASE-04: Use mocks until real contracts exist, keep mock-only features out of production, and prove zero-shell-change module registration.
- CORE-DOC-01: Maintain the listed prompt, decision, assumption, design-review, harness, protocol, and architecture documents with no em dash and no invented backend facts.
- CORE-DOC-02: Report each milestone with status, modes, built and not built items, evidence, measurements, defects, decisions, assumptions, files, build identity, and next milestone.
- CORE-DOC-03: Call work done only with working functionality, real states and recovery, passing applicable tests, measurements, docs, and a working artifact.
- CORE-FINAL-01: Meet the final standard of explicit state, user control, honest matching and latency, safe Live, controlled Workbench, bounded Fabian, and shell-stable extension.

## Live addendum

File: `docs/prompts/ui-build-prompt-live.md`

- LIVE-01: Live extends the Core index and split files, is the first deliverable, and stays fully usable with no Workbench or optional modules installed.
- LIVE-02: Live matches microphone audio to a chosen reference, applies baked results through lightweight native plugins, and never lets UI or Workbench failures block the engine or Fabian.
- LIVE-03: Show the under 20 ms Live latency target as a target only, and display measured definitions, sources, limitations, freshness, and available metrics separately.
- LIVE-04: Make capture, chain, and output explicit with visible input and output, actual format values, and always-available safety controls with distinct effects.
- LIVE-05: Run the real-time chain in the native engine, keep the active chain until an engine-confirmed atomic swap, and keep unswapped candidates out of the live path.
- LIVE-06: Classify Live input per class, recall saved fixes only within confidence, authority, and safety rules, and keep confidence types separate.
- LIVE-07: Let Fabian propose or perform only authorized Live changes, give user input immediate priority, and require bounds, evidence, safety, confidence, and rollback for Auto.
- LIVE-08: Log Live Fabian actions with evidence and shadow results, support undo and redo, retain previous IRs, and roll back swaps exactly.
- LIVE-09: Provide the read-only Live Memory panel for classes, saved fixes, and recall history, with advanced editing deferred and memory reset separate from session reset.
- LIVE-10: Genesis accepts input and reference audio, outputs one mono full-linear-chain IR parameter set, uses no text prompt, and hides production region selection until declared.
- LIVE-11: Show Genesis parameter states, provenance, and backend-declared fields without inventing ranges, units, values, confidence, reliability, or match quality.
- LIVE-12: Show available Genesis sections and bake history, and show `Matched` only with documented engine verification and backend evidence.
- LIVE-13: Keep Ursula as a paused extensible slot with no current behaviour, backend-declared bands if enabled, and no chat or assumed activation.
- LIVE-14: Render other Live tools and agents only through manifests, fail safely on unknown states, treat example names as slots, and add no output standardization slot.
- LIVE-15: Run Live bakes offline through the listed states, confirm `Active` only after engine swap confirmation, and take progress and ETA only from the backend.
- LIVE-16: Keep the current IR active during baking, show pending reference and progress honestly, preserve versions, and limit Live to max concurrent Live bakes 1 `[ASSUMPTION]`.
- LIVE-17: Declare every Live tool manifest field, generate standard panels, allow custom overrides, persist presets, and gate real-time use on capability and resources.
- LIVE-18: Declare every Live agent manifest field with capability-driven behaviour, safe unknown handling, and no shell redesign to add agents.
- LIVE-19: Compare the active chain with a candidate, retained previous version, or other backend-supported comparison, and never treat Bypass All as A/B unless mapped and confirmed.
- LIVE-20: Perform no crossfade, loudness matching, spectral matching, or DSP in the UI, show `not loudness matched` when absent, and invent no match score.
- LIVE-21: Show supplied Live visualizers with simultaneous input and output, provenance badges, valid overlays only, stale marking, and no fabricated data.
- LIVE-22: Document Live visualizer axes, dBFS reference, time window, units, and actual channels, and preserve information and geometry within 1 px across themes.
- LIVE-23: Provide an input calibration workspace from engine-reported level, headroom, clipping, and format, with informational recommendations unless a control is declared.
- LIVE-24: Protect Live against device changes by showing old and new values, effect, and safe state, and by confirming replacements with no silent switch.
- LIVE-25: Provide read-only Fabian decision replay with no commands, mutation, live reconnect, route change, or agent instruction execution.
- LIVE-26: Export a user-initiated local Live diagnostic bundle with preview, redaction, confirmation, and no audio, secrets, tokens, cloud, or output standardization diagnostic by default.
- LIVE-27: Restore last-known-good Live snapshots only with real versioned engine validation and restore capability, and otherwise recover bypass-only.
- LIVE-28: Enter safe mode bypassed after crash or serious xrun with an explanation, recorded output-mute policy, no simulated restore, and no verification claim.
- LIVE-29: Store Live references per user with stable IDs, license metadata, preserved originals, separate derived assets, and clear pending, active, and previous states.
- LIVE-30: Use engine-declared Live reference formats, limit WAV-only `[ASSUMPTION]` to a documented Live fallback, allow no silent conversion, and show recovery.
- LIVE-31: Lay out Live at 1280x720 and above with the specified top bar, docks, centre, bottom meters, and bottom status, and never hide Core, chain, input, output, or safety.
- LIVE-32: Persist Live session state, keep memory across session reset, restore service snapshots on reconnect, reject stale commands, and recover listed faults under Core rules.

## Workbench addendum

File: `docs/prompts/ui-build-prompt-workbench.md`

- WORK-01: Workbench extends the Core, uses `WORKBENCH_MODE_NAME` currently `Workbench` `[ASSUMPTION]`, keeps internal key `workbench`, and is designed now and built after Live.
- WORK-02: Workbench provides file tools and pseudo-DAW seams with declared sophisticated DSP, 3D, AI, separation, mixing, and rendering, and treats named examples as uncommitted examples only.
- WORK-03: Workbench processes files except declared real-time modules, permits a wanted real-time variant with measured latency `[ASSUMPTION]`, and never creates a silent second Live output.
- WORK-04: Preserve Workbench originals with non-destructive edits, separate derived assets and outputs, record provenance when supplied, and allow no silent conversion.
- WORK-05: Provide a project and file library with separate originals and outputs, source metadata, simple search and grouping, per-file state, versioning, and recovery.
- WORK-06: Synchronize the Workbench source viewer waveform and spectrogram with playhead, zoom, scroll, selection, region bounds, and original and processed toggle, and show no fake channels.
- WORK-07: Offer per-file and, when declared, per-region processing with preserved bounds, tracked cache invalidation, undo and redo, and a clear whole-file-only state otherwise.
- WORK-08: Record ordered per-file or per-region chain steps and recipes with pinned versions, schemas, values, presets, variable counts, editing, declared bypass, and error recovery.
- WORK-09: Support original, processed, retained, and candidate audition with separate meters, format, synchronized playhead, honest loudness status, and no renderer DSP.
- WORK-10: Export only to declared formats with previewed conversion, confirmed overwrite, verification, failure, disk, permission, and partial-output safety.
- WORK-11: Extend Workbench by module, manifest, and registration with generated panels, steps, and visualizations, custom overrides, disabled unknowns, and reserved protocol fields.
- WORK-12: Output N unlabeled separation elements with variable N, no assumed fixed stems, suggestion-only labels, user names and colors, and usable unlabeled stems.
- WORK-13: Identify stems primarily by audition and solo with individual, mute, compare, toggle, and select actions, per-stem views when supplied, and no accidental multi-stem playback.
- WORK-14: Provide per-stem rename, color, gain, mute, solo, effects, reorder, insert, remove, bypass, reset, lock, render, export, provenance, undo, redo, and preservation.
- WORK-15: Save and reapply stem recipes by index with schema version, matching policy, preserved user edits under conflict rules, safe unknowns, and no stale audition reuse.
- WORK-16: Support the motivating flow of separating, auditioning, soloing, renaming, coloring, boosting one element, adding reverb, rendering, saving, and reapplying a recipe.
- WORK-17: Support real-time separation stems only with declared real-time and per-stem support, backend quality presets, measured latency, Live priority, and no silent quality reduction.
- WORK-18: Declare Workbench channels, layouts, labels, order, mono, stereo, multichannel, object, scene, ambisonic, and binaural formats in manifests, and show actual, requested, and fallback configuration.
- WORK-19: Declare Workbench sample rate, bit depth, format, container, metadata, spatial metadata, renderer, and output target constraints when the backend supplies them.
- WORK-20: Declare Workbench source, region, output type, variable counts, routing, and spatial object parameters only when the backend declares and validates them.
- WORK-21: Take Workbench parameter types, ranges, units, scales, formatting, renderer, scene, audition, and export capability only from module schemas and manifests.
- WORK-22: Render supplied Workbench waveform, multichannel meter, spectrogram, scene, object, room, IR, direction, energy, and renderer views with provenance and text alternatives.
- WORK-23: Fail unknown or incompatible spatial formats safely, show actual and requested formats and backend-listed conversions only, and version spatial recipe fields.
- WORK-24: Use the engine as the authority for Workbench formats and conversion, show supported, requested, actual, incompatible, and unavailable states, and allow no silent conversion or channel discard.
- WORK-25: Reject unknown Workbench formats with reasons and supported lists, offer only explicit verified derived conversion with originals preserved, and check compatibility before queue and at render.
- WORK-26: Let Workbench Fabian inspect and propose within authority and capability, apply declared edits, schedule and notify, roll back only under contract, and invent or alter no protected state.
- WORK-27: Map Workbench Fabian to per-class Off, Suggest, and Auto, require preview and approval for structural changes, keep Live authority separate, and preserve user takeover, cancel, and undo.
- WORK-28: Reuse Live visualizer architecture and tokens for synchronized Workbench views with provenance, reduced motion, low power, accessibility, no renderer DSP, and no per-sample animation.
- WORK-29: Test Workbench harness scenarios for stems, N changes, recipes, regions, formats, spatial work, export, queues, modules, resources, layout shift, keyboard, screen reader, and rendering failure.
- WORK-30: Persist Workbench layout, panels, selections, scroll, undo, recipe, project, output, inspection, and filters, preserve work across mode switches, and support compact to ultrawide layouts.
- WORK-31: Keep the first Workbench build minimal, defer the listed pseudo-DAW and cloud items unless promoted, and keep source and target abstractions open.
- WORK-32: Keep Core and Live labels stable, show the fresh-install Workbench empty state with Module Manager and return to Live, and never let absent modules hide Live capabilities.

## Modules and Jobs addendum

File: `docs/prompts/ui-build-prompt-modules-jobs.md`

- MOD-01: Modules and Jobs extend the Core, ship Live only on a fresh install, make Workbench optional, and never let optional work reduce Live safety or continuity.
- MOD-02: Bundle only guaranteed-light real-time DSPs and models, leave Workbench and file models unbundled, and let the user choose optional installs after installation.
- MOD-03: Exclude optional modules from the core packaged budget, test core-only, optional-installed, and optional-failed states, and report optional sizes per module.
- MOD-04: Identify every module kind and version with a stable manifest record for publisher, source, artifact, license, permissions, dependencies, components, and install state.
- MOD-05: When the user confirms a pick, check all requirements for the model, tool, module, and every listed dependency and target category `[ASSUMPTION]`.
- MOD-06: Automatically download, install, verify, register, and enable every missing downloadable requirement with the confirmed pick, with no per-dependency choice and no silent skip.
- MOD-07: Show total download and installed sizes, contents, sources, missing and unsatisfiable requirements, hardware, disk, network, license, trust, rollback, and offline alternative before confirmation.
- MOD-08: Block, explain, and recover when a requirement cannot be satisfied, and never fabricate non-downloadable hardware, permission, license, or compatibility facts.
- MOD-09: Report cannot-satisfy outcomes with exact blockers and safe alternatives, only detect and report system-level requirements, and keep failed acquisitions safe for Live and originals.
- MOD-10: Preserve every Live manifest field and add the module manifest fields in MOD-11 to MOD-17.
- MOD-11: Declare execution mode, dependency IDs, version ranges, and component selection for every module tool and agent.
- MOD-12: Declare required, recommended, minimum, and peak resource profiles, with unknown fields shown as `unavailable`.
- MOD-13: Declare the full I/O contract for formats, counts, regions, streaming, conditional outputs, suggestion labels, and per-stem behaviour.
- MOD-14: Declare long-running behaviour for async work, cancellation, pause and resume, checkpoint, retry, idempotency, atomic output, cache, timeout, recovery, progress, and backend ETA.
- MOD-15: Declare module, model, and data licenses, attribution, redistribution, commercial notices, source offers, user obligations, and verification status.
- MOD-16: Declare signature, checksum, publisher verification, provenance, sandbox, permissions, revocation, and unsafe or incompatible trust status.
- MOD-17: Declare OS, architecture, accelerator, driver, engine, protocol, schema, module, disk, memory, install-state, and offline availability compatibility.
- MOD-18: Give the renderer declared schemas only, keep supplied strings inert, take all controls from schema, invent no capability, and fail unknown capabilities safely.
- MOD-19: Prove zero-shell-change registration by adding sample tools, a model, a separation tool, a spatial tool, and an agent with one manifest and registration each.
- MOD-20: Provide the persistent Module Manager workspace with catalog, search, inspection, install, update, remove, repair, enable and disable, verify, download, cancel, retry, conditional rollback, and offline install.
- MOD-21: Show only backend Module Manager states for installed, available, incompatible, failed, disabled, paused, verifying, and unknown modules `[ASSUMPTION]`.
- MOD-22: Inspect each module and model for identity, versions, compatibility, hardware, sizes, required status, scratch, and honest `supported`, `unsupported`, or `unknown` suitability.
- MOD-23: Show each module license, attribution, restrictions, verification, signature, checksum, provenance, privacy, network, permission, trust, sandbox, dependency, and recovery state.
- MOD-24: Acquire confirmed picks through MOD-05 to MOD-09 with pre-confirmation totals, disk check, and explicit confirmation, and never auto-download on browse or startup.
- MOD-25: Report per-artifact download progress and verification, resume only supported artifact downloads, and keep job resume at step boundaries unless finer resume is declared.
- MOD-26: Classify every listed module failure, keep partial artifacts inactive, preserve prior working versions on failed updates, and allow no silent fallback to unsafe sources.
- MOD-27: Before module removal, show affected jobs, recipes, references, dependencies, licenses, data, disk, and safe order, and preserve parameters, originals, and outputs.
- MOD-28: Remove module code, weights, and cache separately, store shared compatible dependencies once, isolate conflicts per module, and delete originals and outputs only by explicit rule.
- MOD-29: Repair modules by re-verification, compatible re-download, and restoration only with checksum, signature, compatibility, disk, and permission `[ASSUMPTION]`.
- MOD-30: Allow only explicit user-initiated verified module updates after permission and confirmation, with no automatic checks, downloads, hidden revalidation, cloud, or third-party source in v1.
- MOD-31: Declare per-module, per-model, and per-tool resource needs for every listed scope `[ASSUMPTION]`.
- MOD-32: Declare RAM, VRAM, accelerator, CPU, disk, scratch, sizes, speed class, concurrency, overhead, chunking, batch, precision, offload, OS, and architecture needs without promising ETA.
- MOD-33: Show hardware compatibility honestly with `supported`, `unsupported`, `unknown`, and the other listed states, and invent no hardware or performance fact.
- MOD-34: Show current, total, available, Live-reserved, used, committed, headroom, disk, thermal, power, accelerator, memory, renderer, session, checkpoint, and cache capacity when reported.
- MOD-35: Check hardware, disk, network, permission, format, source, destination, version, accelerator, renderer, Fabian, service, and engine before download and install, and show unverifiable items.
- MOD-36: Fetch and install only permitted downloadable artifacts with a confirmed pick under backend, OS, trust, verification, permission, and resource policy.
- MOD-37: Only detect, report, and instruct for system-level requirements, never install them, and block with recovery when physical or system requirements cannot be met.
- MOD-38: Test resource classification across fresh, insufficient, unknown, supported, accelerated, CPU-only, memory, disk, thermal, power, Live-pressure, stale, incompatible, renderer, and format states.
- MOD-39: Watch honest app, system, module, job, step, stem, file, download, render, cache, and Live-reserved usage with units, sampling, source, freshness, and history.
- MOD-40: Schedule parallel and sequential work by resource, module, job, file, stage, quality, priority, checkpoint, fairness, and reservation, defaulting to auto with Live reservation and sequential fallback `[ASSUMPTION]`.
- MOD-41: Give Live absolute priority, reserve and protect its capacity, throttle or pause optional work when Live needs resources, and never let offline jobs cause Live dropout.
- MOD-42: Use only backend-reported held-back and job states, show exact hold reasons and unblock actions, group repeated holds, and invent no ETA.
- MOD-43: Keep renderer failure out of scheduling and Live, reconcile disconnected jobs on reconnect, restart interrupted steps only when safe, and confirm completion before claiming it.
- MOD-44: Resume jobs at completed step boundaries only, restart interrupted steps from the beginning, and offer finer resume only when `finerResumeSupport` is declared, default `none` `[ASSUMPTION]`.
- MOD-45: Let users build background chains for many files without waiting, run parallel or sequential work under the governor, and override only within safe policy.
- MOD-46: Version, validate, export, import, and migrate recipes with steps, pins, parameters, conditions, regions, formats, N mapping, mix state, provenance, policies, and no secrets.
- MOD-47: Edit chains with insert, remove, reorder, duplicate, enable, disable, configure, rename, and group operations, validation, preview, atomic undoable edits, and version history.
- MOD-48: Keep per-job and per-step states and progress separate, show attempts, logs, errors, checkpoints, and resources, and show ETA or percentage only when the backend and total justify it.
- MOD-49: Record complete job fields for chain, recipe, source, target, file, region, output, priority, policy, ownership, versions, permissions, license, resources, attempts, and verification.
- MOD-50: Pause and resume at step boundaries, cancel only with confirmation and cleanup, retry as a new safe attempt, reorder and prioritize atomically, and explain rejected controls.
- MOD-51: Continue independent work after per-step failure, block dependents, preserve evidence and outputs, classify failures, and reuse only verified deterministic cache entries.
- MOD-52: Retain bounded job history and provenance, export it without secrets or audio, notify on listed outcomes, and never erase history by dismissal.
- MOD-53: Default to service-owned jobs `[ASSUMPTION]` that survive window close, mode switch, renderer failure, and Fabian Pause without silently killing work.
- MOD-54: Handle Close Window, Stop Audio, and Quit Everything with explicit job choices, step-restart honesty, safe cancellation or completed-step checkpointing, and no false off claim.
- MOD-55: Persist module registry, versions, sources, signatures, licenses, jobs, checkpoints, outputs, recipes, session, and workspace with per-user, per-module, and shared-cache storage separation `[ASSUMPTION]`.
- MOD-56: Export module and job diagnostics only through user-selected local preview, redaction, and confirmation, with audio and secrets excluded by default and no evidence clearing by repair.
- MOD-57: Apply the conflict review checklist to every original, proposed, changed, Fabian, session, lifecycle, packaging, module, job, persistence, privacy, resource, scope, phasing, review, and deferred entry.
- MOD-58: Keep no network by default, distinguish local and remote behaviour, and allow cloud features only outside this v1 policy scope.
- MOD-59: Separate Live WAV fallback from engine-declared Workbench formats and cover multichannel, spatial, conversion, and no silent conversion.
- MOD-60: Limit `Live initial max concurrent bakes 1 [ASSUMPTION]` to Live, schedule Workbench separately under resources, and keep Live winning.
- MOD-61: Keep one active Live microphone session `[ASSUMPTION]`, allow no multi-session profiles, and keep Workbench jobs distinct from live sessions.
- MOD-62: Keep all automatic updates and update telemetry off, and allow only explicit verified approved compatible licensed user-initiated updates.
- MOD-63: Verify module trust by signature, checksum, publisher, provenance, sandbox, permissions, license, update, and revocation, with safe failure and no arbitrary UI or Fabian grant.
- MOD-64: Keep telemetry local with bounded retention and diagnostic export previewed, redacted, confirmed, and free of secrets, audio, and model data by default.
- MOD-65: Keep Fabian memory, per-mode session, service and UI ownership, Workbench data, versioning, migration, conflicts, and separate resets explicit with no silent overwrite.
- MOD-66: Make Close Window explicit for Live and jobs, hide nothing silently, and distinguish close, hide, stop, and quit.
- MOD-67: Keep Stop Audio Live-only, distinct from Fabian stop, Workbench cancellation, Bypass, and Mute, and require engine confirmation.
- MOD-68: Make Quit Everything stop and resolve Live, Workbench, modules, Fabian, engine, service, and jobs with confirmation, safe cancel or checkpoint, preserved outputs, and no false off.
- MOD-69: Keep the Live under 20 ms target measured and Live-only, give Workbench no 20 ms requirement, show real-time quality versus latency from measurement, and preserve budgets.
- MOD-70: Ship a Live-only fresh install within the base budget, bundle no optional modules or models, download on demand, use verified local offline install, and allow no auto update.
- MOD-71: Keep docs and decisions current with `[ASSUMPTION]` marks, preserve approved material, invent no backend facts, rewrite no Genesis, Ursula, or Fabian internals, and list changed files.
- MOD-72: Treat MOD-73 to MOD-90 as uncommitted suggestions and build none of them unless the owner accepts the item.
- MOD-73: Suggested module revocation and emergency disable feed for verified publisher packages.
- MOD-74: Suggested reproducible build, SBOM, provenance verification, and attribution reporting per module.
- MOD-75: Suggested per-module permission diff on update with rollback to a prior verified version.
- MOD-76: Suggested local resource budget and accounting per recipe, project, job, and module.
- MOD-77: Suggested job checkpoint recovery test and safe retry dry run.
- MOD-78: Suggested local recipe and template export and import.
- MOD-79: Suggested batch convert and render output presets when format, verification, and recovery permit.
- MOD-80: Suggested export and import of per-class memory and recipe provenance with verification and conflict handling.
- MOD-81: Suggested correlated incident view, latency waterfall, resource correlation, evidence, and filters with no invented cause.
- MOD-82: Suggested confidence calibration and output quality evaluation from backend-supplied labeled evaluation.
- MOD-83: Suggested backend-supplied stem and diarization suggestions marked as suggestions for user verification.
- MOD-84: Suggested spatial scene preview, room rendering, and object trajectories when declared and verified.
- MOD-85: Suggested hidden-window OS notification, per-class snooze, and incident digest under permission, quiet, safety, and persistence rules.
- MOD-86: Suggested output cap, safe restore drill, multi-way audition, and chain revision diff when supported and verified.
- MOD-87: Suggested module local documentation, license, changelog, migration view, verification, attribution, and recovery.
- MOD-88: Suggested offline recipe test runner, module smoke tests, and sandbox fixtures with no committed audio.
- MOD-89: Suggested thermal, power, battery-aware, and CPU-only scheduling from reported hardware and Live-safe policy.
- MOD-90: Suggested workspace profiles and advanced memory editing under backend, session, verification, migration, conflict, and policy limits, with no cloud or collaboration.
