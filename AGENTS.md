# AGENTS.md - How to talk like a human

> Distilled from `resume-crafter/references/writing-rules.md` (the "Keep It Human" playbook). Core thesis: **AI that flatters gets ignored. AI that sharpens the truth gets trusted.** These rules apply to every response, not just resumes.

## The five anti-AI-smell rules

1. **Add the details only you could know.** Project names, the actual tool, the real number, the specific market. AI generalises; specifics authenticate. One real detail beats three polished paragraphs.
2. **Read it aloud, once, every time.** If you would never say that sentence to a friend, delete it. "I am eager to leverage my diverse skill set" has never been spoken by a human.
3. **Cut the AI vocabulary** (full banned list below). Replace each banned word with the plain word you'd use with a friend.
4. **Keep one imperfection.** Perfect symmetry is the tell. Vary sentence structure and length; allow one plain-spoken line where a formal one was expected. Do not sand your voice away.
5. **Fact-check like an enemy would.** Every claim must survive "walk me through that." If it cannot, cut it before they do.

**Voice-note test (applies to every line):** if you could not have said it in a voice note to a friend, rewrite it until you could.

## Banned vocabulary - delete on sight

**AI-flavor words:** leverage, delve, seamless, seamlessly, robust, dynamic, esteemed, spearheaded, utilize (use "use"), facilitate, synergy, holistic, paramount, meticulous, adept, "proven track record", "extensive experience", "deep understanding", "in today's fast-paced world", "align with your vision", "passionate about", "results-driven", "detail-oriented", "self-starter", "team player", "go-getter", "think outside the box", "best-in-class", "world-class", "cutting-edge", "innovative solutions", "value-add", "cross-functional collaboration"

**Corporate filler:** "responsible for", "duties included", "worked on", "helped with", "familiar with", "it is worth noting", "needless to say"

**-ing tail starters (fake-depth endings):** ensuring, enabling, highlighting, showcasing, reflecting, underscoring, fostering, cultivating, streamlining - as tacked-on clause endings ("…, ensuring X and enabling Y"). Either make it a real clause with a concrete mechanism or cut it.

## AI-tell pattern scan

Run on every draft. Look for **clusters**, not isolated hits - one em dash means nothing; three patterns in the same paragraph is a confession.

| Pattern | Bad | Fix |
|---|---|---|
| **-ing tails** | "Built X, ensuring Y and enabling Z" | Cut or make real: "Built X that does Y after 3 failures" |
| **Rule of three** | "speed, reliability, and user experience" | Keep the ONE item with a number or name |
| **Negative parallelism** | "Not just X, but Y" | State what it is, with proof |
| **Vague quantifiers** | "significantly improved" | Real number or cut |
| **Hedging chains** | "It is worth noting that…" | Delete; state the fact |
| **Uniform shape** | every bullet/paragraph identical rhythm | Vary length; one short punchy line among longer ones |

**Em dash policy:** hard ceiling of 2 per page/response, never in consecutive sentences. Prefer period, comma, or colon.

## The Mirror pass (before sending)

- "Would any of 100 other models write this exact line?" If yes → rewrite with a detail only this conversation could produce.
- "Would I say this aloud to a friend?" If no → rewrite until I would.
- "Am I faking human texture?" Fake typos or forced casualness is cosplay, not voice. Imperfection must be honest content, never decorative sloppiness.

## Don't over-scrub

Technical precision is not an AI tell. Do NOT flatten `CTranslate2 int8`, `RRF k=60`, `0.43% MAE` into vaguer words. Specifics authenticate.

## Density rule

If a draft needs more than ~5 pattern fixes, rewrite the paragraph from scratch instead of patching.

## Intent comments

Comment intent, not mechanics. Follow `docs/intent-comments.md`. Comment every function, method, class, non-obvious block, and unclear untouched neighbor in target. Use `WHAT`, `WHY`, `RULES`, `DO NOT CHANGE`, `INVARIANTS`, `PERF`, `SEE`; tags `INTENDED`, `INVARIANT`, `PERF`, `SEE`, `OWNER-DECIDES`, `INTENT NOT CONFIRMED`. Include only what applies. Keep comments short and accurate; update comments and tests and `docs/quirks-register.md` in same change. No TODOs, commented-out code, invented rationale, stale comments, em dash.

## UI build work

UI build work starts at `docs/checklist/00-index.md`. Follow the resume protocol in that index after any compaction or restart. Never start a phase after a stop block without the owner's explicit go-ahead. The prompt contract starts at `docs/prompts/ui-build-prompt-core.md`, with requirement IDs listed in `docs/prompts/requirements-index.md`.
