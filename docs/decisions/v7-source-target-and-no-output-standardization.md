# V7 Source Target And No Output Standardization

Status: Proposed
Date: 2026-12-11
Tag: [ASSUMPTION]

## Decision

Keep **source and target abstraction open**. Current source = microphone and file; later possibly output target. Current target remains current Live output and Workbench rendered output and module output; no output-standardization target. Source and target independently versioned in protocol and manifests and recipes and jobs and workspace. Future output target and appropriate measurement workflow can be added later without shell redesign; current scope doesn't design output standardization. Future output target and measurement workflow isn't currently promised.

**Do not design speaker and headphone output standardization.** Do not add current output measurement and calibration screens for output standardization. Do not promise and imply output standardization. Do not assume same sound across drivers and in-device processing and output devices and playback conditions and measurement and training and feasibility and hardware and microphone matching and reference measurement and output measurement and calibration and testing. Do not add current UI and suggested addition and module and recipe and format and Fabian and diagnostic and packaging and persistence and telemetry and test and doc and roadmap and note implying output standardization. If owner explicitly reopens output standardization, define and validate separately; current source and target seam is enough.

## Conflicts checked

Audio I/O; output; rendering; references; spatial; source; target; no invented backend; no output standardization and measurement and calibration and promise and claim and screen and workflow and hardware and data and feature and test and scope and deferred and suggested.
