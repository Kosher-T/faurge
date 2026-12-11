# V7 Formats And Latency

Status: Proposed
Date: 2026-12-11
Tag: [ASSUMPTION]

## Context

Original `WAV-only [ASSUMPTION]` reference fallback conflicts with Workbench format scope. Original under-20-ms statements were app-wide; scope change makes Live and Workbench latency differ.

## Decision

**Live references:** supported formats engine-declared. WAV-only `[ASSUMPTION]` can apply only as documented Live reference fallback when engine contract isn't available. No silent conversion and no silently replacing and no invented conversion. **Live latency:** target under 20 ms `[ASSUMPTION]`; actual measured separately and honestly. Live device and driver and buffer and format limitations shown.

**Workbench:** many formats and sample rates and bit depths and channel layouts and containers and multichannel and spatial and output and metadata when engine and modules declare. No WAV-only and no global format assumption. No silent conversion and no silently dropping channels and no silently downmixing and no invented output and no invented conversion. Explicit derived conversions and requested and actual and fallback and verification and original preserved and output naming and confirmation and format and module and recipe and job and output compatibility checks. **Workbench has no 20 ms requirement.**

**Real-time Workbench variant:** measured latency and quality vs latency choice from declared options; no promised time. **Under-20-ms target applies to Live only.** Source and target abstraction can include microphone and file and later output target but no output-standardization feature and current measurement and calibration screen and claim. Future output target and measurement workflow isn't currently added. UI renderer performance budgets remain separate and unchanged.

## Conflicts checked

Reference format; audio format; sample rate; bit depth; channels; spatial; conversion; export; calibration; input/output; safety; latency and measurement and real-time and renderer and packaging and scope and no output standardization.
