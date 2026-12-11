# V7 No Auto Update

Status: Proposed
Date: 2026-12-11
Tag: [ASSUMPTION]

## Decision

No automatic updates v1 for Faurge app, modules, models, recipes, module catalog. Fresh install doesn't silently fetch.

Selecting newer model and tool and module and version can trigger explicit acquisition and verified download and installation and verification. Selecting missing requirements can trigger download and installation and verification. Selecting update check or update requires explicit user request and confirmation. No automatic checks and no automatic update and no silent version change. No auto update checks in v1. No update telemetry.

User-initiated update check and update requires explicit user confirmation and artifact verification and checksum and signature and publisher and source and version and license and attribution and permission changes and capability changes and format changes and resource changes and compatibility and migration and rollback when backend verified rollback contract and safe verification permits; otherwise cancel and recover and explain and active job safe handling and previously working version preservation. No network bypass and no cloud and no unreviewed and no unsigned and no incompatible and no permission and no version and no source and no publisher and no license change.

App update and module update and model update and recipe migration are separate. User can pin and disable and roll back and repair and remove and reinstall and verify and inspect changelog and license and version and permission and provenance. Failed update preserves working and safe and clear and recover and no silently unsigned and incompatible and unreviewed and permission and version and source and publisher and license change. Security revocation and emergency disable can block activation if backend supports and user informed.

**Offline.** Cached verified artifacts and owner-signed catalog metadata can update and reinstall and verify without remote repo when complete and compatible and verified and user-initiated. No arbitrary local-file and unsigned and unverified and third-party and incompatible and unsafe fallback.

## Conflicts checked

No auto update; packaging and signing and license and version and compatibility and trust and rollback and session and job and recipe and format and permissions and telemetry and network and diagnostic and renderer and Fabian and module and model and output and source and target and diagnostic and recovery `[ASSUMPTION]`.
