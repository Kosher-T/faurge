# Genesis Synth Contract — The Numbers She Outputs (v1, mic-modeling MVP)

Genesis never outputs sound. She outputs **17 numbers between 0 and 1**,
and a fixed, learn-nothing box translates them into `ir.wav`, the same way
every time. Training adjusts the numbers; the box never changes. Fabian's
live convolver reads the same `ir.wav` files, so what training hears is
what the product plays.

## The 17 knobs, in plain words

**Tone (6 knobs): the mic's frequency fingerprint.**
Six fixed positions across the vocal range — 100, 250, 630, 1600, 4000,
9000 Hz — each knob sets that spot louder or quieter, ±12 dB. Fixed
positions (not learned) so 6 numbers do the work of 18. Between the spots
the box draws a smooth curve with no kinks (the same no-overshoot math as
Ursula's render), then builds a short filter from that curve.

**Early echoes (8 knobs): the box and body around the sound.**
Eight fixed delays — 0.5, 1, 2, 4, 8, 16, 32, 64 milliseconds — each knob
sets how loud that echo is, from silent up to full. This is what makes a
cheap capsule sound boxy and a good one sound open: the first bounces.

**Start delay (1 knob): breathing room before the sound.**
0 to 50 ms of silence up front. Some chains hit late; the knob says when.

**Sparkle rebuild (2 knobs): what cheap gear loses on top.**
Drive (how hard, 0 to 1) and mix (how much of it blends back in, 0 to 1).
Rebuilds air above ~8 kHz that cheap capsules smear away. Best-effort by
nature — destroyed highs have no exact inverse — judged by ear-equivalent
metrics, never sample accuracy (see `docs/dsp.md` Part 4).

Total: 6 + 8 + 1 + 2 = **17 numbers**. No loudness knob on purpose:
every IR is peak-normalized at build, and loudness is Fabian's job anyway.

## The box (fixed, deterministic)

1. Draw the smooth tone curve through the 6 tone knobs.
2. Build a short filter from the curve (linear-phase FIR, same family as
   Ursula's repair render).
3. Add the 8 echoes at their fixed delays.
4. Shift everything by the start delay.
5. Blend in sparkle per drive/mix.
6. Peak-normalize. That file is `ir.wav`.

Every step is smooth: a small nudge to any knob makes a small change to
the sound. That smoothness is a hard requirement, not a nicety — learning
only works if downhill exists everywhere. No cliffs, no on/off switches.

## Translation table (net 0..1 → physical)

| Knobs | 0 | 0.5 | 1 |
|---|---|---|---|
| Tone ×6 | −12 dB | 0 dB | +12 dB |
| Echoes ×8 | silent (−inf) | −30 dB | 0 dB (full) |
| Start delay | 0 ms | 25 ms | 50 ms |
| Drive | clean | medium | hot |
| Mix | dry (no exciter) | half | full |

## Deliberately missing (room work, later)

Long tails (anything past 64 ms), per-band decay times, density/diffusion
knobs — the Task 1 room-transfer vocabulary. The mic MVP doesn't need them
(short chains live under 100 ms), and every extra knob is search surface she has
to cover for no MVP benefit. They join as Task 1 knobs with their own
contract version (v2), never silently.

## How training uses this

Loss is computed on **audio** (proposed convolved audio vs ideal audio:
CLAP similarity + multi-scale spectral terms), never on the 17 numbers.
Two different knob settings that make the same sound are equally correct —
the contract guarantees the sound, not the knobs. The target IR bank (MicIRP
× DAPS pairs) only ever gets *convolved* during data generation; the net
never regresses onto IR waveforms directly (phase alignment makes that
intractable — see `docs/genesis.md` Part 4).
