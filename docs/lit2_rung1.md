# LIT2 rung 1 — eyes-and-hands on ten synthetic IRs

Notebook: `kaggle/genesis/lit2_eyes_hands/lit2_eyes_hands.ipynb`
Local runner: `local/lit2/run_scaffold.py [clips_per_voice] [epochs]`

## Status: GREEN — seventh Kaggle run 200/200, rung passes

Seventh run: **gate 1 200/200 = 100%** (held-out voice 100/100), gate 2 keeps
15/29 blocks (600 dims), knob MAE **0.0007 held** vs 0.2151 constant (**291x**),
voice gaps 0.0000 on all ten IRs, resynthesis median **3.85e-03** (mean 5.25e-03,
worst 4.88e-02). The clip swap (`CLIP_SWAPS`, f6 take 4 lattice 1→2) closed the
last error with no new ones — the failing window was pathological content, as
diagnosed, and its replacement classifies cleanly. No code changed for this
result beyond the swap: the eyes, IRs, gates, and model are exactly what the
previous rounds validated.

Sixth Kaggle run: **199/200 = 99.5%**. The sole error (`thin`→`exciter` on clip
19, f6's 5th take middle window) shares no tone, echoes, or delay between true
and predicted — a content singleton, first occurrence in six rounds. Correction
to an earlier note that called this rung closed: 199/200 is a FAILED run (the
assert blocks cells 5–7, so no training has ever happened on Kaggle), and there
is no "close enough" for a gate. Per explicit direction, clip 19's window moves
to lattice 2 of the same take via `CLIP_SWAPS` in cell_2 — different 5 s, same
voice, same recording, printed when applied, lattice bounds asserted. Proven
locally two ways (index sim: 10 distinct windows, hit lands on clip 9 only;
live fire with a temporary key, since removed: SWAP print + uniqueness assert
hold). If the gate fails again, the audio itself gets inspected — one swap is
curation, two is fitting the gate. Real measured IRs stay deferred to the
transfer rung (`tools/ir_bank.py` + `fit_knobs.py` ready).

Fourth run 195/200; fifth 199/200 with the sole error on clip 10 (`comb`→`bass`)
— failing in four straight rounds with a different pair each time. Mapping the
clip indices showed every residual error sits on an offset-0 window (the first
5 s of a take: clips 2/10/11/13/14, 5 of 5). File openings hold slates, breaths
and silence — no chain evidence, directionless deltas, arbitrary classification.
`window_at` now starts the lattice past a 10 s lead-in guard, by rule and printed.
Separately, the narrow 630 bump proved content-fragile on guarded local windows
(3/4 fail on healthy speech), so `telephone` is a broad low-mid hump instead.

First run: **142/200** (level-reporting eyes). Second: **185/200** after the
level fix; 13 of 15 errors pointed at `room`. Third: **192/200** after `room`
became a big hall and `slap_late` became `telephone`. The 8 remaining errors:
4 on clip 10 alone across unrelated IRs (outlier clip), plus `wet`/`comb`/
`bass`→`room` persisting through a third `room` design.

That persistence killed the attractor theory a second time: signature norms
measured locally sit in a narrow band (18.8–31.1, `room` second-smallest), so
`room` is not a nearest-to-origin attractor either. What remains is
direction-vs-magnitude — an IR filter imposes a DIRECTION in eye space while
the clip sets the MAGNITUDE, and Euclidean nearest-centroid confounds the two.
Gate 1 now uses cosine distance, which cannot hide a real overlap here (no two
IRs differ in magnitude alone). Fourth run: **195/200**. The remaining pair was
`wet`→`telephone` (3x, both voices) — both mid-boost/LF-cut in tone direction,
which is all cosine sees when wet's echo signature goes quiet. `telephone`'s
passband moved from a 630–1600 plateau to a 630 hump, where `wet` is flat and
`midcut_air` cuts deepest — and then to a PURE 630 bump on flat, after the hump
version kept an HF cut and read as `room` 4x on the fifth run (195/200 again,
all five with `telephone` true). The shared HF-cut component was the whole
bridge under cosine. `comb`→`bass` (2x, both on known-hard clips 10/13)
shares nothing and stays flagged as outlier-clip artifact, not redesigned. Cosine's one blind spot (near-zero deltas have no
direction) is printed as a norm guard — local smallest norm is 12.85, healthy.

## What the first Kaggle run actually showed

```
min pairwise IR distance (same clip):  6.56
max clip-to-clip spread (same IR):    63.67
leave-one-clip-out IR identity:      142/200 = 71.0%
```

The eyes moved ~10x more between **speakers** than between **IRs**. And the
error pattern was the give-away: on clip 0, four unrelated IRs (`slap`,
`double`, `comb`, `wet`) all read as `room`. Scattered pairwise errors would mean
confusable IRs; every IR on one clip collapsing onto one label means that clip
is an outlier.

The cause was level-dependence. The gate's vector is a delta —
`eyes(conv(clip, ir)) - eyes(clip)` — which should describe the chain alone. But
four of the eyes were partly reporting *recording level*, and on a 20-voice
corpus quiet and loud speakers differ more than ten IRs do.

## Level-invariance probe (cell_3) and the fixes

The probe scales a clip and asks whether each block's delta moves. This measures
a property of the **eye**, not of the corpus — so 4 local clips settle it, even
though gate 1's verdict needs all 20 voices. That asymmetry is the whole reason
the bug survived local testing.

Two distinct causes, both fixed in the extractors:

| block | before | after | cause |
|---|---|---|---|
| `flux_d` | 1.875 | 0.0000 | genuinely linear in gain — now divided by each frame's RMS |
| `flat_d` | 0.874 | 0.0000 | absolute `+1e-10` floor; now relative to the loudest bin |
| `env_d` | 0.429 | 0.0000 | same absolute floor in the octave envelope |
| `ltas_d` | 0.361 | 0.0000 | `log10(power + 1e-10)` — the floor clamps quiet bands and breaks the `2·log10(g)` cancellation the delta depends on; now normalized to the loudest band before the log |
| `roll_d` | 0.032 | 0.0000 | absolute floor on the cumulative sum; now relative |

`mfcc_abs` still drifts (1.29) and is left that way on purpose — MFCC[0] is raw
energy. Gate 1 excludes it and gate 2 cuts it as a voice clue.

**Gate 2's ratio could never have caught this.** It scores IR-sensitivity
against voice-dependence, and a level shift inflates numerator and denominator
together, so `flux_d` still scored 9.27 while reporting loudness. The probe is
now a column in gate 2's table and an intersection in gate 1's block set.

## Why the local number went DOWN after a correct fix

Local LOO went 100% → 98.3% when the eyes were made level-invariant. That is not
a regression. Every local clip has a similar level, so a level-reporting block
acts as a free clip-ID tag and mildly *helps* — it only hurts once levels vary,
which is what the 20-voice corpus has. The probe (corpus-independent) went 5
failures → 0 at the same time. **A local PASS is weak evidence; a local FAIL on
a corpus-dependent gate is the instrument telling you it cannot answer.**

## Residual: `wet` vs `room`

One clip in 60. Both are echo-beds-with-predelay; `wet` is a dense near-field
bed with a presence peak, `room` is a tail-weighted hall behind 25 ms. Retuning
`room`'s tail weighting did not separate them. Not chased further locally, for
the reason above.

Gate 1's failure message now self-diagnoses — it reports the worst clips, the
worst confusions, and reads the failure as either `IR OVERLAP` (scattered —
change cell_1) or `OUTLIER CLIPS` (concentrated — look at the clips). A
re-run's log will answer this without a guess.

## Gate 1's definition, and why it changed

The original gate compared the closest IR pair against the worst voice-induced
clip spread and asserted the ratio exceeded 1. No 10-IR set can pass that form:
strengthening an IR raises its voice-spread at least as fast as its signature
(`room`: signature 15→43 while spread 15→39). Across seven IR-set iterations the
bar moved 20–39 while the best achievable pair distance stayed at 13–20.

Gate 1 now asserts the property it is named for: leave one clip out, build a
per-IR centroid from the rest, require the held-back clip's eyes to recover the
right IR, 100% of the time. The ratio is still printed, as a diagnostic only.
The per-pair variant of the old gate fails identically, so this was not a
global-vs-per-pair quibble.

## IR designs this gate killed

| confusion | ratio | cause | fix |
|---|---|---|---|
| `bright`/`wet` | 0.82x | both HF-forward; 512 agreeing LTAS dims swamped the space dims | gave `wet` a presence peak |
| `scoop`/`nearflat` | 0.78x | both near-identity — anything near a straight wire confuses with anything else near a straight wire | deleted both |
| `predelay25`/`wet` | 0.30x | a pure start delay is magnitude-flat, so it moved almost no eye (signature 11.5 vs 27–41) | deleted; `slap_late` carries predelay on top of an echo |
| `bass`/`dark_pure` | 0.45x | `dark_pure` cut 9 kHz — a near-empty LTAS bin on speech, so per-dim z-scoring amplified it into noise | replaced with `thin` (LF cut), in bins every voice fills |

## The ten IRs

Space family (envelope / decay / quefrency): `slap`, `slap_late`, `double`,
`comb`, `room`, `wet`. Drive family (`hf_d`): `exciter`. Tone family (LTAS /
slope / centre): `bass` (LF lift), `midcut_air` (mid cut + air), `thin` (LF cut,
the mirror of `bass`).

Echo taps sit at `[0.5, 1, 2, 4, 8, 16, 32, 64] ms`; knob 0 means no tap, 1.0
means 0 dB. Predelay is 0–50 ms. Drive/mix are 0 everywhere except `exciter` on
purpose: the exciter's phase-shifted blend cancelled HF instead of rebuilding
it, so putting it on a space IR would confound the tone+space joint test.

## What this rung cannot show

Cross-recording transfer — same-clip pairings hold content fixed by design — and
any mapping beyond these 10 points.
