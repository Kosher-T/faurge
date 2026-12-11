# V7 Model And Module Storage

Status: Proposed
Date: 2026-12-11
Tag: [ASSUMPTION]

## Context

Optional modules and model weights and caches and recipes and jobs need disk ownership and removal and recovery and retention and licensing.

## Decision

**Model storage [ASSUMPTION]:** per-user app-data directory and per-user module directory and shared cache directory and temporary download directory and output directory; module code and model weights and cache and temp and originals and outputs and recipes separate. Models and artifacts can also be per-module and shared cache when backend uses sharing; UI shows actual location and shared dependency. Disk quota and retention and pruning and cleanup and version and migration and backup and recovery and removal and repair policies documented. `[ASSUMPTION]` cache eviction preserves originals and outputs and checkpoints and active jobs and in-use files and user recipes and active modules; never evict source and uncheckpointed work and verified modules in use.

Shared dependencies are stored once when artifact and version and source and checksum and signature and platform and accelerator and runtime and license and compatibility permit sharing. Conflicting dependency versions can coexist in isolated per-module environments. Installed module and model and tool and version and source and checksum and signature and publisher and license and attribution and permissions and provenance and schema and recipe pins recorded. Cache key includes source and recipe and tool and module and version and params and format and relevant output and source hash and region when applicable. Originals preserved; derived and converted and rendered and stems separate. Removing module and cache and output and code and weights separately; no originals and outputs removed by default; no silent breakage. Removal checks whether any installed module needs shared dependency; shared dependency removed only when no installed module needs it; removing module offers to remove dependencies nothing else uses. Session reset doesn't erase originals and Fabian memory and outputs; memory reset separate. No secrets and session tokens and raw audio and model data in logs and exports. No cloud.

## Conflicts checked

Disk; cache; originals; outputs; references; recipes and versioning and migration and license and attribution and per-class memory and session and diagnostic and removal and repair and retention.
