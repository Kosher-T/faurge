# V7 Module Trust And Integrity

Status: Proposed
Date: 2026-12-11
Tag: [ASSUMPTION]

## Context

Optional modules can contain executable code and model artifacts. Previous third-party trust and permission management was deferred. V1 scope changes require trusted module acquisition and verification.

## Decision

**V1 module source.** Faurge installs modules only from the **owner-signed catalog**. Third-party catalogs and modules aren't supported in v1. Checksum verification and cryptographic signature verification are mandatory. Checksum and signature verification can't be skipped, weakened, or replaced by publisher reputation.

**Display.** Module Manager shows publisher and verification state and verification evidence and checksum and signature and source and version and license and attribution and provenance and permissions and compatibility and incompatible and failed and unavailable and disabled and update and remove and repair and revocation and `[ASSUMPTION]`. Signature and checksum and verified publisher show origin and integrity; they don't prove safety. Unknown and unsigned and incompatible and unsafe and unverified and incompatible and paid and unlicensed and insufficient and permission and disk and hardware and renderer and Fabian and engine and service and output and source and target and renderer and `[ASSUMPTION]` can't silently run.

**Privilege.** Modules run as **separate processes**. Each module process has **no more privilege than Faurge app**. No module receives elevated and admin and root and system and renderer and Fabian and service and arbitrary-command and permission and secret and audio and output and network and filesystem and GPU and accelerator and Live and Workbench and cloud and cloud-exclusion and output-target and source-target and renderer-access and service-command and shell and process and print and share and open and reveal and dialog and download and install and update and remove and repair and verify and disable and enable and restart and pause and resume and cancel and stop and close and quit and lock and unlock and backup and restore and migration and `[ASSUMPTION]`. No permission expansion and no Fabian granting and no arbitrary UI injection and no renderer module code and no service permission escalation. No full permission model and no per-OS sandboxing in v1.

**Extension seam.** Later permission model can declare per-module permissions and per-operation grants and per-platform sandbox policy and trust tiers and permission review and revocation and restricted network and restricted filesystem and restricted audio and restricted renderer and restricted Fabian and restricted service and restricted output and restricted source and restricted target and restricted accelerator and restricted disk and restricted memory and restricted CPU and restricted GPU and restricted VRAM and restricted thermal and restricted session and restricted diagnostic and restricted recovery `[ASSUMPTION]`. Current v1 doesn't promise sandboxing stronger than app privilege. Unknown capabilities and unknown permission and unsafe and incompatible and unverified modules fail safely. Crash isolation and resource limits and restart and recovery required; failed verification and partial install can't activate. Failed update and failed repair and failed remove and failed render and failed disk and failed permission and failed hardware and failed checksum and failed signature and failed source and failed repo and failed artifact and failed checkpoint and failed output and failed renderer and failed Fabian and failed engine and failed service and `[ASSUMPTION]` can't activate.

**Open source.** Faurge project being open source means anyone may fork it; this is separate from what app installs. Forked apps can't make upstream Faurge app accept third-party catalogs and modules in v1; fork owner can make their own policy in fork.

## Conflicts checked

Third-party agents; tools; trust; renderer; Fabian; IPC; permissions; secrets; downloads; update; safe mode; errors; offline and local install and repo and artifact and source and checksum and signature and verification and sandbox and sandboxing and packaging and release and disk and hardware and output and renderer and session and diagnostic and recovery and restart and `[ASSUMPTION]`.
