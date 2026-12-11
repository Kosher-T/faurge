# FAURGE UI Build Prompt v7 Core. Visual direction and review gates

Source: former `docs/prompts/ui-build-prompt-core.md` section 6. Requirement IDs in this file use the prefix `CORE-VIS`.

CORE-VIS-01. Desired feeling: precise, calm, confident, quietly alive, crafted, in control, and looked after. Concrete checks replace adjectives. The checks in CORE-VIS-02 to CORE-VIS-08 define each quality.

CORE-VIS-02. **Precise.** Interface labels units. Numerals are tabular. Widths stay stable. Layout does not shift. Provenance is shown. Stale, fault, and unavailable states are explicit. Geometry stays within 1 px across themes. Real measurement is not implied.

CORE-VIS-03. **Calm.** Idle remains resting. Token timings govern motion. Flashing, noise, and glow cannot obscure measurement. Quiet mode hides no faults. Reduced-motion passes.

CORE-VIS-04. **Confident.** The app invents no match, confidence, health, or success. The interface shows accepted, working, result, and fault states. Recovery is named. Safety is reachable. Capture and jobs cannot hide.

CORE-VIS-05. **Quietly alive.** Press responds within one frame. Token hover, press, state, and layout transitions apply. Feedback reflects real state. Ambient motion is capped. There is no idle decoration. Safety is immediate.

CORE-VIS-06. **Crafted.** Tokens are generated. Grid, type, spacing, and material are documented. Contrast and focus are checked. Contact sheets are recorded. Flicker, banding, subpixel landing, and excess overshoot fail. Review and taste review are recorded.

CORE-VIS-07. **In control.** The user can take over, lock, undo, and redo where supported, pause Fabian, invoke Bypass All and Mute Output, stop audio, and cancel Fabian suggestions. Authority is explicit. Uncertain actions confirm. There are no silent changes.

CORE-VIS-08. **Looked after.** Capture, health, resources, and jobs are visible. Recovery, retained faults, diagnostics, safe mode, per-class memory, disk, downloads, and module risks are shown. There are no silent device, routing, or volume changes.

CORE-VIS-09. Reject clutter, generic dashboards, mascots, uninformative decoration, purple-gradient AI styling, cookie-cutter SaaS layout, decorative cards, and effects without information. Contribute an original identity. Do not copy DAWs or streamers. Do not claim another product's design. The builder retains aesthetic and structural invention inside these constraints. No theme reduces accessibility. Hierarchy serves actual audio work. Avoid novelty that obscures state. A distinct Faurge identity must survive in both Live and Workbench and in installed modules.

CORE-VIS-10. **OWNER VISUAL REFERENCES.** The owner supplies references here or in a linked local file: apps, screenshots, mood, layouts, type, color, material, motion, anti-references, preferred density, and audio-tool comparisons. Mark absent references `[ASSUMPTION]`. Do not invent that references exist. References guide taste. Measurable accessibility, honesty, performance, and functional requirements still apply. Matching a reference pixel for pixel is not a requirement unless the owner says so. Make taste feedback easy by presenting clear artifacts, specific questions, and what can change cheaply.

## Anti-generic rules

CORE-VIS-11. No default purple-gradient AI styling or generic SaaS hero or dashboard patterns.

CORE-VIS-12. No fake meter, spectrum, match score, confidence, progress, stem label, processing effect, hardware compatibility, or download percentage.

CORE-VIS-13. No decoration that hides or distorts audio state, selection, source, output, provenance, or errors.

CORE-VIS-14. No uniform card grid substituted for a real workflow. Panels earn their place with information and action.

CORE-VIS-15. No novelty that breaks keyboard access, reduced motion, contrast, scaling, layout stability, or Live safety.

CORE-VIS-16. No hiding complexity by removing required truthful states. Progressive disclosure must keep safety and the current effect visible.

## Review gates

CORE-VIS-17. Before building further past a gate, the builder produces screenshots or recorded clips, short evidence, a recommendation, and what needs owner taste judgment. Then the builder **stops for owner approval**. Checklists and automated tests do not substitute for approval. Gate 1 is design directions. Gate 2 is the Core. Gate 3 is the visualizer. Gate 4 is the docking shell. Gate 5 is the Workbench shell. The module manager, stem mixer, and queue should also have owner taste review before polish if reached. Required artifacts go in `docs/design-reviews/`. At Gate 1, show both directions, the scorecard, and the owner references used. At each later gate, compare the current build to the selected direction and the previous approved state. Show changed files, tests, and known issues. The owner may override or request at most two refinements at Gate 1. Owner approval at later gates is required before further implementation.

CORE-VIS-18. Two visually distinct representative directions explain typography, color, material, density, visualizer integration, hierarchy, placement, and feeling. Score legibility, hierarchy, distinctive identity, accessibility, motion restraint, implementation and performance cost, emotional match, honesty, and recovery. Recommend and select. Do not stall or choose silently. Record the rejected direction, rationale, screenshots, and decision in `docs/design-direction.md` and `docs/decisions/`. Limits: two directions, two refinements, six hours or one workday. The owner may override. Show fresh-install, Live, Workbench, stem mixer, queue, and module manager screenshots when applicable.

CORE-VIS-19. **The Core.** The Core is persistent nondockable and nonclosable top-level chrome across modes. It is not a mascot. States: Listening, Analyzing, Shadow Testing, Applying, Recalling, Matched, Struggling, Manual, Fault, and Offline. Add a Workbench state projection only if the backend reports it. Do not infer a Live match from Workbench activity. Token-defined color, shape, and motion apply per state. Do not infer state from Genesis confidence or a visual difference. `Matched` requires documented engine reference-similarity verification and backend `Matched` evidence. Otherwise show `match not measured`. Match is separate from confidence. The Core opens the timeline and Why. Reduced-motion and low-power modes preserve state. The Core never hides. `Stop Audio`, `Bypass All`, `Mute Output`, `Fabian Pause`, capture state, service fault, notifications, resource pressure, and the Live-active indicator remain reachable in Workbench. The Core never disappears behind module UI.
