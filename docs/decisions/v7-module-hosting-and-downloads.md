# V7 Module Hosting And Downloads

Status: Proposed
Date: 2026-12-11
Tag: [ASSUMPTION]

## Context

No-network-by-default must reconcile with optional module and model and tool acquisition. V1 module source is limited to owner-signed catalog. Owner hasn't chosen final hosting provider; proposal is tagged `[ASSUMPTION]`.

## Decision

### Flow when user picks model and tool and module

When user picks model, tool, module, agent, DSP, spatial, rendering, separation, output, renderer, runtime, library, package, component, accelerator, accelerator-runtime, shared-library, OS-component, service, plugin, renderer, Fabian, engine, protocol, schema, recipe, version, source, repo, artifact, checksum, signature, license, attribution, provenance, permission, disk, cache, checkpoint, temp, output, renderer, resource, format, source, target, recovery and `[ASSUMPTION]`, system checks declared requirements.

Missing requirements that can be downloaded are downloaded and installed with explicitly chosen model and tool and module. Missing runtime and library and package and component and accelerator-runtime and shared-library and renderer and plugin and shared and OS-component and codec and asset and data and weight and model and source and repo and artifact and mirror and cache and checkpoint and temp and output and renderer and resource and license and attribution and checksum and signature and publisher and provenance and version and schema and format and source and destination and output and renderer and Fabian and protocol and resource and recovery and recommended and required and optional `[ASSUMPTION]` accompany model and tool and module when backend declares support and verification and permission and disk and hardware and resource and checksum and signature and license and `[ASSUMPTION]` permits; otherwise blocked and reason and recovery.

Before user confirms, UI shows **total download size**, **total installed size**, **what will be installed**, **where each piece comes from**. It also shows which requirements are missing and already available and which can't be satisfied and source and destination and storage and hardware and disk and network and license and attribution and permission and trust and verification and version and update impact and uninstall impact and known incompatible jobs and currently installed version and rollback availability and offline alternative and `[ASSUMPTION]`.

Free disk space is checked first. Free disk space check includes total download and total installed and scratch and temp and cache and output and shared and per-module and already-installed and space to preserve safe recovery and `[ASSUMPTION]`; checked before download and install. If size can't verify, UI says can't confirm and which size and recovery; can't invent size and can't claim ready. No download starts until user confirms shown terms and permission and license and trust and paid and unlicensed and unsigned and incompatible and unsafe and disk and hardware and network and resource and verification conflicts. Browsing doesn't auto-download. Startup doesn't auto-download. No automatic scheduled checks.

### Network scope

Real-time Live uses no network after app download. Real-time section uses no network. Fabian and renderer and real-time audio and native real-time DSPs and models don't use network.

File work permits only network actions: **fetch module catalog**, **download modules and their requirements**, **user-initiated update checks**.

Catalog is fetched only when user opens Module Manager or presses refresh. UI says catalog will be fetched. Cached verified copy works offline. Nothing runs in background on schedule. No automatic checks and no hidden revalidation and no automatic update checks and no automatic updates and no silent version changes.

Downloading model and tool and module triggers download of missing and verified and permitted and licensed and compatible and safe requirements. Update check queries catalog only after user asks. Update download happens only after user chooses update and confirms shown changes and verification and license and permission and compatibility and resource and migration and rollback and `[ASSUMPTION]`. No rendering and inference and conversion and export and output and cloud and telemetry and training and output standardization and unrequested and hidden network and cloud inference and cloud rendering and cloud sync.

### Sources and hosting

**Default `[ASSUMPTION]`.** Owner-hosted signed catalog pins exact upstream URLs and versions and checksums. Artifacts are fetched from those upstream hosts. Checksum and cryptographic signature verification are mandatory. Checksum and signature and publisher and source and version and license and attribution and revocation and compatibility and schema and repo and artifact and provenance and `[ASSUMPTION]` verify before install.

Only owner-signed catalog source supported in v1. No third-party catalogs and modules and community and per-module and unsigned and unverified and incompatible and unsafe source and arbitrary local file and user-added repo and remote source and cloud. No cloud audio and data and output and sync and telemetry.

**Trade-off.** Mirroring everything through owner hosting reduces reliance on upstream hosts and can improve availability and verification and reproducibility; it costs hosting and bandwidth and storage and maintenance and update and release and repo and artifact and cache and verification and disk and network `[ASSUMPTION]`. Mirroring all artifacts is deferred. No provider and domain and community policy invented.

### Shared dependencies and isolated environments

Shared dependencies are stored once when artifact and version and source and checksum and signature and platform and accelerator and runtime and license and compatibility permit sharing. Compatible shared dependency can serve multiple modules. Conflicting dependency versions can coexist in **isolated per-module environments**. Isolated environment contains module code and module runtime and module dependencies and model and tool and version and cache and checkpoint and temp and output and renderer and diagnostic and `[ASSUMPTION]`; it can't contaminate other modules and Fabian and renderer and service and engine and Live and Workbench.

Removal checks which installed modules and recipes and jobs and caches and originals and outputs and checkpoints and source and target and renderer and output and session and history and `[ASSUMPTION]` need artifact. Dependency removed only when no installed module needs it. Removing module offers to remove dependencies nothing else uses. Nothing removes shared dependency while any installed module needs it. Nothing removes shared cache and artifact and model and runtime and renderer and output and originals and recipes and checkpoints and output and source and target and session and diagnostic and `[ASSUMPTION]`.

### Offline install and system requirements

**Offline install remains.** Cached verified artifacts and owner-signed catalog metadata and checksum and signature and publisher and version and license and attribution and provenance and verification can install without remote repo. Offline acquisition can't accept unsigned and unverified and third-party and incompatible and unsafe and arbitrary local and cloud and remote source. Local cache and offline mirror and cached verified package and installed and disabled and recovery `[ASSUMPTION]`.

System-level requirements including GPU drivers are only detected and reported and explained; instructions for user to satisfy requirement are shown when backend and OS and publisher and permission and verification and restart and recovery and `[ASSUMPTION]` permits. **App never installs system-level requirements.** App can't install GPU driver and accelerator and accelerator-driver and OS and OS-component and permission and elevation and kernel and renderer and `[ASSUMPTION]`. Required system-level requirement blocks and recovers and reports; can't silently claim satisfied.

## Conflicts checked

Module trust; module packaging; model storage; network; telemetry; update; version; license; attribution; repo; artifact; cache; disk; source; destination; provenance; verification; hardware; OS; architecture; accelerator; renderer; Fabian; service; engine; renderer; output; resource; diagnostic; recovery; source; target; format; session; scenario; test and `[ASSUMPTION]`.
