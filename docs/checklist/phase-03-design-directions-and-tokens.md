# Phase 03. Design directions and tokens

## Goal

Produce two visually distinct design directions, the token foundation, and the Gate 1 owner review package. The builder stops for owner approval at Gate 1 before building the shell.

## Read first

Read `docs/prompts/core/visual-direction-and-review-gates.md` (CORE-VIS-01 to CORE-VIS-18), `docs/prompts/core/visualizers-motion-tokens-and-harness.md` (CORE-TOK-01), and `docs/prompts/core/working-rules-and-scope.md` (CORE-SCOPE-01). Read any owner visual references the owner supplied, or record their absence as `[ASSUMPTION]` under CORE-VIS-10.

## Regression step

Run `git status`. Then run every Phase 01 and Phase 02 check command recorded in the progress file. The expected result is exit code 0 from each command and the Phase 02 budget evidence still present. A failing result is any earlier check that now fails, and the builder fixes that failure before presenting Gate 1.

## Items

### P03-01. Record owner visual references or their absence

Do this: Collect the owner-supplied references for apps, screenshots, mood, layouts, type, color, material, motion, anti-references, density, and audio-tool comparisons, or record absence as `[ASSUMPTION]`.
Implements: CORE-VIS-10.
Check: Run `npm run smoke`. The expected result is exit code 0 and a references note that either links each supplied reference or states that references are absent. A failing result is an invented reference, a missing link, or a pixel-match requirement that the owner did not state.
Evidence: `docs/progress/evidence/phase-03/P03-01.md`.

### P03-02. Build two distinct representative design directions

Do this: Build two visually distinct directions that each explain typography, color, material, density, visualizer integration, hierarchy, placement, and feeling.
Implements: CORE-VIS-01, CORE-VIS-09, CORE-VIS-18.
Check: Run `npm run harness -- --scenario gate1-directions-render`. The expected result is `PASS gate1-directions-render` with both directions rendering at 1280x720 without layout shift. A failing result is one direction only, identical directions, or a direction that hides a required state.
Evidence: `docs/progress/evidence/phase-03/P03-02.md`.

### P03-03. Score both directions and make a recommendation

Do this: Score legibility, hierarchy, distinctive identity, accessibility, motion restraint, implementation and performance cost, emotional match, honesty, and recovery for each direction, recommend one direction, and state what can change cheaply.
Implements: CORE-VIS-18, CORE-VIS-02, CORE-VIS-03, CORE-VIS-04, CORE-VIS-05, CORE-VIS-06, CORE-VIS-07, CORE-VIS-08.
Check: Run `npm run smoke`. The expected result is exit code 0 and a scorecard file with one score row per direction per criterion. A failing result is a missing criterion, an unscored direction, or a silent choice with no recommendation.
Evidence: `docs/progress/evidence/phase-03/P03-03.md`.

### P03-04. Apply the anti-generic rules to both directions

Do this: Remove purple-gradient AI styling, generic SaaS patterns, fake meters and scores, state-hiding decoration, substituted card grids, accessibility-breaking novelty, and hidden truthful states from both directions.
Implements: CORE-VIS-11, CORE-VIS-12, CORE-VIS-13, CORE-VIS-14, CORE-VIS-15, CORE-VIS-16.
Check: Run `npm run harness -- --scenario gate1-anti-generic`. The expected result is `PASS gate1-anti-generic` with zero fake-readout fixtures in the rendered directions. A failing result is any fake meter, match score, confidence, progress value, or hardware claim in the actual screenshots.
Evidence: `docs/progress/evidence/phase-03/P03-04.md`.

### P03-05. Create the token source foundation

Do this: Create the single W3C token source with semantic names for color, typography, spacing, sizing, density, radii, elevation, glow, borders, opacity, blur, z-layers, motion, easing, springs, stagger, icon grid, hit targets, and focus ring, plus Comfortable and Compact densities.
Implements: CORE-TOK-01.
Check: Run `npm test -- tokens-source`. The expected result is passing tests that prove CSS variables and TypeScript types generate from the one source. A failing result is a hand-edited generated file, a raw style value in a production component fixture, or a missing category.
Evidence: `docs/progress/evidence/phase-03/P03-05.md`.

### P03-06. Validate token contrast and geometry honesty

Do this: Validate light, dark, high-contrast, and reduced-transparency contrast, state coverage, and theme geometry within 1 px for numeric readouts.
Implements: CORE-TOK-01, CORE-VIS-02, CORE-VIS-06.
Check: Run `npm run harness -- --scenario gate1-token-contrast`. The expected result is `PASS gate1-token-contrast` with contrast values at or above WCAG 2.2 AA and geometry differences within 1 px. A failing result is any theme pair over 1 px, a contrast value below AA, or a changed numeric readout between themes.
Evidence: `docs/progress/evidence/phase-03/P03-06.md`.

### P03-07. Capture the Gate 1 review package

Do this: Capture screenshots of both directions, the fresh-install state, Live, Workbench, the stem mixer surface, the queue surface, and the module manager surface where applicable, and write the specific taste questions for the owner.
Implements: CORE-VIS-17, CORE-VIS-18.
Check: Run `ls docs/design-reviews/gate-1`. The expected result is exit code 0 with one named screenshot file per listed surface. A failing result is a missing surface, a missing question list, or screenshots with no recorded direction labels.
Evidence: `docs/progress/evidence/phase-03/P03-07.md`.

### P03-08. Record the Gate 1 decision path

Do this: Prepare `docs/design-direction.md` with space for the selected direction, the rejected direction, the rationale, screenshots, and the owner decision, within the limits of two directions, two refinements, and six hours or one workday.
Implements: CORE-VIS-17, CORE-VIS-18.
Check: Run `test -f docs/design-direction.md`. The expected result is exit code 0 and a file that records the recommendation and leaves the owner decision field explicit. A failing result is a preselected direction with no owner field or a missing rejected-direction record.
Evidence: `docs/progress/evidence/phase-03/P03-08.md`.

## Artifacts

Produce both direction builds, the token source and generated outputs, the Gate 1 screenshots, the scorecard, a runnable direction demo with build identity at `docs/progress/evidence/phase-03/build-identity.md`, and the prepared decision record.

## Owner review. Gate 1

The builder stops for owner approval at Gate 1. The owner reviews these exact artifacts in `docs/design-reviews/gate-1/`: one screenshot per direction at 1280x720, the fresh-install screenshot, the Live screenshot, the Workbench screenshot, the stem mixer screenshot, the queue screenshot, and the module manager screenshot, plus the scorecard from `docs/progress/evidence/phase-03/P03-03.md`. The builder records what it sees in each screenshot in the P03-07 evidence file. If the builder cannot view images, the evidence file says so and the owner gate carries the visual judgment. The owner may override or request at most two refinements. The builder proceeds only after the owner records approval or an override in `docs/design-direction.md`.

## Stop block

First, update `docs/progress/ui-build-progress.md` with what was completed, what evidence exists, decisions made, open issues, anything BLOCKED, the Gate 1 status, and the exact first action after owner approval. Second, leave the working tree in a clean state that shows only intended changes, and say so. Third, print this message and then stop all work: "PHASE 3 COMPLETE. I will not continue until you run /compact and tell me to continue."
