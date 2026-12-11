# V7 Two Mode Shell And Live First

Status: Proposed
Date: 2026-12-11
Tag: [ASSUMPTION]

## Context

Faurge v6 was Live-only. Scope change adds Workbench for offline file work and optional modules without reducing Live safety and speed.

## Decision

Ship one shell with **Live** and **Workbench** modes. User-facing name for second mode reads `WORKBENCH_MODE_NAME`, currently `Workbench` `[ASSUMPTION]`; owner hasn't finally picked name. Keep internal mode key `workbench`. Changing `WORKBENCH_MODE_NAME` renames user-facing prose only. Live is first deliverable and fresh install only requires Live. Workbench and modules are optional and designed now and built later. Shared Core and tray and Bypass All and Mute Output and Stop Audio and Fabian Pause and notifications and resource view and command palette and safety and diagnostics stay reachable. Live and Workbench workspaces persist separately. Switching modes can't stop Live and cancel jobs and change routing and reset chains and hide background. Live remains visible and safe in Workbench. Fabian uses shared layout commands and per-mode policy.

## Conflicts checked

Product scope; information architecture; Core; tray; safety; notifications; resources; workspaces; Fabian; session; deferred; sequencing; phasing.

## Confidences and consequences

Mode name and which Workbench features are built first can change `[ASSUMPTION]`. Shell work must reserve seams without blocking Live. No claim Workbench backend exists.
