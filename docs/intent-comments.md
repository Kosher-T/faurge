# Intent comments

Purpose: a future agent must learn what a block is MEANT to do before touching it, without relying on the name or reverse engineering. Comments record intent, not mechanics. Applies to any project.

## Scope

Comment every function, method, class, and non-obvious block in the target feature that you read, change, or add during this run. Comment untouched neighbors in the target if their intent was unclear to you and you resolved it. Do not comment the whole repo.

## Form

Each function or method gets a short block comment or docstring matching the file's existing style: Python docstrings; JS block comments above the function. Aim for 2 to 8 lines. Do not restate code line by line. Include only parts that apply:

1. `WHAT:` operator-visible behavior in plain words.
2. `WHY:` operator need or design decision behind this behavior.
3. `RULES:` exact rules enforced, including limits, order of operations, clamps, defaults, and what wins when settings conflict.
4. `DO NOT CHANGE:` deliberate odd behavior, with evidence from docs, tests, or commit hash. Tag it `INTENDED:` for grep.
5. `INVARIANTS:` what must always hold, such as idempotence, same input same output, cache key fields, or a stored value that must not change because of growth. Tag it `INVARIANT:`.
6. `PERF:` performance contract, such as keyed update, no rebuild, coalesced per display refresh, bounded search, or cache keyed on X and cleared on Y. Tag it `PERF:`.
7. `SEE:` test names and doc sections that pin this behavior. Tag it `SEE:`.

Find comments with grep tags `INTENDED:`, `INVARIANT:`, `PERF:`, `SEE:`. Unresolved questions use `OWNER-DECIDES:` plus a one-line description and a pointer to the matching progress-file entry. Other tags can carry `INTENDED`, `INVARIANT`, `PERF`, `SEE`, or `OWNER-DECIDES` content when appropriate; don't duplicate every tag.

## Evidence

Write intent only from evidence in code, tests, docs, commits, or project notes. If intent can't be confirmed, write `INTENT NOT CONFIRMED:` plus what code does today. Never invent rationale. Never invent odd behavior, invariants, performance contracts, evidence, tests, or commit hashes.

## Freshness

Update comments in the same commit as code changes. Remove stale comments. No TODOs. No commented-out code. Comment-only changes must not change behavior or compiled output bytes. Put comment-only changes in their own commits named `docs(<feature>): intent comments for <area>`. Review and revert separately. If two renderer files share a block, insert identical comment text in both; diff check must still pass.

## No em dash

No em dash in comments and documentation.


## Quirks register

Maintain `docs/quirks-register.md`. Before removing and changing odd-looking behavior, agent checks register and searches `INTENDED:`. Agent adds register entry only from owner's own statement. No inferred quirk and no invented rationale and no invented test and no invented commit.

Required per entry: short description; owner's stated reason in owner's words; date; where it lives in code; test that pins it. A quirk added to register gets test that fails if quirk removed; test and register and change ship in same change.
