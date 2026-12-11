# V7 Module Packaging

Status: Proposed
Date: 2026-12-11
Tag: Source scope facts from owner; numeric budgets remain `[ASSUMPTION]`.

## Context

Core packaging budgets existed for complete app. Scope change says app ships only guaranteed-light real-time DSPs and models; Workbench and file models aren't bundled; user downloads selected modules and models after install.

## Decision

Fresh install = Live only. Base packaged app budget under 250 MB `[ASSUMPTION]`, clean build under 2 GB `[ASSUMPTION]`, GPU and RAM and idle and frame and startup and core disk budgets remain unchanged. Base size test excludes optional modules and models and caches and downloads and user originals and outputs, but doesn't claim they are small and doesn't remove them from runtime testing. Optional modules and per-model disk and VRAM and runtime and download and installed size report separately. Optional modules install only on explicit user choice. Before user confirms model and tool and module acquisition, UI shows total download size, total installed size, what will be installed, where each piece comes from. Free disk space is checked first. Offline install from cached verified owner-catalog artifacts remains available. No Workbench feature and model is required for Live.

## Conflicts checked

Packaged app size; clean build; GPU; VRAM; disk; fresh install; offline; references; licensing; packaging; no test weakening.

## Consequences

Marketing and packaging can't advertise bundled Workbench and model support. Module manager and signing and license and attribution and offline packaging work moves to Modules and Jobs addendum.
