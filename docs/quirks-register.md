# Quirks register

This register lists deliberate behaviors that look odd. It starts empty. No entries are invented.

## Rules

An agent adds an entry only from owner's own statement. It can't infer a quirk from surprising code, old comments, tests, history, docs, name, style, bug report, or guess. Agent can't invent owner's stated reason, date, code location, test, commit, or evidence. If intent can't be confirmed, agent uses `INTENT NOT CONFIRMED` in comments; it can't add register entry.

Before removing and changing odd-looking behavior, agent checks register and searches `INTENDED:`. Before changing and removing registered quirk, agent follows `docs/intent-comments.md`, finds test and doc evidence, and checks owner requirement.

Required per entry: short description; owner's stated reason in owner's words; date; where it lives in code; test that pins it. Owner's reason can be short quotation and date supplied by owner. Code location and test name must point to real code and real test.

A quirk added to register gets test that fails if quirk removed. Register update and test and code change and comment update ship in same change. If comment-only change adds register entry? No; register additions require owner statement and test and change, not comment-only.

## Entries

No entries.
