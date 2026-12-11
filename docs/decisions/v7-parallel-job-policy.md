# V7 Parallel Job Policy

Status: Proposed
Date: 2026-12-11
Tag: [ASSUMPTION]

## Context

Workbench requires simultaneous and sequential file processing and resource awareness. Live has initial max concurrent bakes 1 `[ASSUMPTION]`, which must not incorrectly block Workbench and can't let Workbench sacrifice Live.

## Decision

**Default `[ASSUMPTION]`: auto scheduling with sequential fallback.** Resource governor chooses parallel and sequential per chain and job and recipe and file and step and stem; user can request sequential and parallel and concurrency and per-resource and per-module and per-job and per-file and per-step and order and priority and checkpoint and quality policy and reserve capacity and pause and cancel and retry and reorder and reorder scheduled and reorder queued and reorder files and reorder recipes and reorder per-stem and reorder per-step according safety. User override can't defeat hard safety and Live priority and backend max and license and sandbox and disk and memory and OS and resource hard caps.

Scheduler reserves and protects CPU and RAM and GPU and VRAM and accelerator and disk and thermal and I/O and network and downloads and render and cache and scratch and Live headroom. Watches own and system and per-job and per-step and per-stem and per-file and per-module and render and cache and checkpoint and download usage when reported and Live pressure and xruns and latency and dropout risk. Live baking `max concurrent bakes 1 [ASSUMPTION]` applies only to Live and doesn't constrain Workbench.

**Live always wins.** Offline and rendering and inference and downloads and Fabian and network optional work can't cause Live dropout. Scheduler pauses and throttles and sheds and checkpoints and reduces concurrency and defers and cancels only per safe policy. Held back state and exact resource and current and required if known and reserved and what unblocks and possible user actions and Live preemption and safe point and no ETA unless backend. Unknown resource can't mean assumed capacity. Failed render and disk and permission and thermal and module and hardware and checkpoint and restart can't harm Live and originals and previous output.

## Conflicts checked

One bake; one active session; resource; rendering and telemetry; hardware; parallel and sequential; Live and Workbench; job queue and scheduling and cancellation and retry and reorder and priority and failure and recovery and close and stop and quit.
