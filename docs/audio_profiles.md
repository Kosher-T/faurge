# Faurge: Supported Audio Profiles

> **System Note:** Faurge categorizes audio profiles based on the specific subsystem designed to correct them. The deterministic Specialists handle mathematically ruined signals, Ursula handles dynamic/frequency imbalances, and Genesis handles spatial reconstruction.

---

## The "Impossible" Raw Signal Errors (Handled by The Specialists)

These are the mathematically ruined or highly polluted signals that the Fabian orchestrator triages via specialist C++ plugins before triggering the AI agents.

- **Hard-Clipped Audio:** Signals from a user who yelled or overloaded their microphone, causing the waveform to flatline at 0 dBFS and create severe inharmonic distortion.
- **Environmentally Corrupted Audio:** Streams polluted by non-stationary background interference, such as HVAC hum, street sirens, background babble, or mechanical keyboard clacks.
- **Bandwidth-Limited / Truncated Audio:** Audio restricted by poor transmission mediums (like cheap Bluetooth headsets or rotary phones) that truncate frequency extremes. This requires dual-band spectral excitation: upper-harmonic saturation to restore high-end fidelity, and subharmonic synthesis to reconstruct missing low-end fundamentals.
- **Overly Reverberant Audio:** Audio plagued by late acoustic reflections (e.g., an untreated, echoey bedroom) that must be mathematically deadened before Genesis can apply a new room profile.

---

## Dynamic & Frequency Imbalances (Handled by Ursula)

These are structurally intact but dynamically messy audio streams that need "The DSP Surgeon" to balance them against the Reference Audio.

- **Plosive & Proximity Popping:** Massive bursts of air hitting the microphone capsule that require surgical, dynamic low-frequency ducking so the natural bass of the voice isn't permanently hollowed out.
- **Sibilant Audio:** Harsh, piercing "S" and "T" sounds that require rapid, targeted high-frequency compression.
- **Off-Axis or "Muddy" Audio:** Recordings suffering from poor microphone technique or cheap hardware, causing proximity boominess or imbalanced EQ curves.
- **Volume-Mismatched Audio:** Raw streams that fail to hit professional broadcast loudness (Target LUFS) or lack a consistent dynamic range to sit properly over game audio or background music.

---

## Spatial & Timbral Disconnects (Handled by Genesis)

These are clean, balanced signals that simply exist in the wrong physical reality and need "The Spatial Alchemist" to re-contextualize them.

- **Incorrect Acoustic Space (Room Mismatch):** Audio recorded in a deadened booth that needs to inherit the precise early reflections, pre-delay, and decay tails of a completely different environment, like a concert hall.
- **Cheap / Mismatched Hardware Profiles:** Audio captured on a budget USB mic that needs to mathematically inherit the phase-accurate frequency response and high-end sheen of a premium reference microphone.
- **Diegetic / Object Resonance:** Clean audio that needs to sound as if it is constrained by the LTI physics of a specific object, such as resonance from a plastic boombox.