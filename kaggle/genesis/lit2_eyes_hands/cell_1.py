# ══════════════════════════════════════════════════════════════════════════════
# LIT2 EYES-AND-HANDS — TEN IRs, SUPERVISED KNOBS, GATES BEFORE TRAINING
# ══════════════════════════════════════════════════════════════════════════════
# The literacy rung the staged run-1 report calls for. One question: do the
# eyes carry the chain? Ten synthetic IRs (exact by construction, zero fit
# residual), same-clip pairings (input dry, reference through the IR), target =
# the 17 knob values directly. No audio loss, no torch twin in the loop — if
# the model cannot regress known knobs from its eyes here, no audio loss was
# ever going to rescue it; if it can, the audio loss gets a known-good start.
#
# STRUCTURE (gates enforced, in order):
#   cell_4  GATE 1 — no-confusion, measured the only way that means anything:
#                    leave-one-clip-out, can the eyes name the IR? Every one
#                    of the ten must be recovered on every held-back clip, so
#                    there is no clip whose eyes cannot tell two IRs apart.
#                    This replaced a distance-ratio gate (closest IR pair vs
#                    the worst voice-induced spread) that no 10-IR set could
#                    pass: strengthening an IR raises its voice-spread at
#                    least as fast as its signature, so the bar always moved
#                    at least as fast as the thing it was measuring. It caught
#                    real confusions (bass/dark_pure, bright/wet) all the same,
#                    and the ratio is still printed as a diagnostic.
#   cell_5  GATE 2 — correlation audit: IR-sensitivity vs voice-dependence per
#                    eye block, keep/cut by the stated rule. The Tier-2 blind
#                    estimators (RT60/EDT/C50/DRR/tail/phase-lin) all failed
#                    locally (ratios 0.17–0.63, confounded by tone or constant)
#                    and are CUT unless they pass here on Kaggle data.
#   cell_6  knob-MSE on the kept eyes, held-out VOICE, constant baseline.
#   cell_7  verdict.
#
# WHAT THIS RUNG CANNOT SHOW: chain reading across recordings (same-clip
# pairings hold content fixed by design — cross-recording comes later), or
# IR mapping beyond 10 points. Ten grossly-different IRs prove the plumbing
# and the eyes; subtlety is stage 3.

import numpy as np
import torch
from pathlib import Path

N_KNOBS = 17

# ── THE TEN IRs (knob values 0..1; tone shown in dB in cell_2's print) ──────
# Echo tap delays are fixed: [0.5, 1, 2, 4, 8, 16, 32, 64] ms. Echo knob 0
# means "no such tap", 1.0 means 0 dB. predelay is 0..50 ms.
#
# These ten replaced three earlier designs that gate 1 killed. Each replacement
# is a lesson, not a tweak:
#   bright vs wet   0.82x — both were HF-forward tone curves, so 512 agreeing
#                   LTAS dims swamped every space dim.
#   scoop/nearflat  0.78x — two IRs that were BOTH near-identity. Anything
#                   close to a straight wire is confusable with anything else
#                   close to a straight wire.
#   predelay25      0.30x — a pure start delay is magnitude-flat, so it moved
#                   almost no eye (signature 11.5 vs 27-41 for every other IR).
#   dark            voice-confounded — a broad HF shelf's effect scales with the
#                   speaker's own spectrum, so its clip-to-clip spread (34.8)
#                   matched its signature. dark_pure fixes this by leaving the
#                   low end flat, so the cut lands the same on every speaker.
#
# RULE THE TEN NOW FOLLOW: every IR must move a DIFFERENT eye-block family hard
# enough that its signature beats the worst voice swing. Signature strength
# means space (echo taps), or a tone shape that does not chase F0 (pure LF
# boost, pure HF cut, mid cut), or the exciter's HF rebuild.
IRS = {
    # ── space family: read by the envelope / decay / quefrency eyes ──────────
    # One unity early reflection plus a slight presence tilt (a lone 0.5 ms tap
    # is the mildest IR there is; without the tilt it collided with comb).
    "slap":      dict(tone=[0.50, 0.50, 0.50, 0.68, 0.58, 0.52],
                      echo=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                      predelay=0.0, drive=0.0, mix=0.0),
    # Bandpass, telephone-style: mids kept, both ends cut. This slot used to
    # be slap_late (one 16 ms tap behind 30 ms), which failed 9 times on the
    # second Kaggle run — on BOTH voices, and against TWO different rooms. A
    # single tap's ring depends on what the speech is doing one tap-length
    # apart (vowel, stop, silence), so its eye vector wobbles clip to clip
    # while dense beds average out. No repositioning of room could fix a wobble
    # at the other end. A broad two-sided tone shape is content-robust by
    # construction, and unlike every tone IR here (bass lifts LF, thin cuts
    # only LF, midcut_air cuts mids and boosts air, wet peaks presence).
    # Predelay stays covered twice over (wet 20 ms, room 40 ms).
    # Retuned twice. First a plateau at 630-1600 overlapped wet's peak at 1600
    # in tone direction (wet read as telephone 3x). Then the 630 hump version
    # still cut HF like room does, and telephone read as room 4x — the shared
    # HF-cut component was the whole bridge under cosine. Now it is a PURE
    # 630 bump on flat: no HF cut, no LF cut, no echoes. It shares nothing
    # with room (HF cut + late echoes + delay), sits opposite midcut_air's
    # 630 cut, and peaks a full octave below wet's 1600.
    # Retuned a third time: the narrow single-knob bump proved content-fragile
    # locally — it passed on some windows and failed 3/4 on healthy speech cut
    # 10 s later, because a narrow bump only registers when the passage has
    # energy right there. Broad low-mid hump instead (+7 dB across 250-630 Hz,
    # flat elsewhere): speech always fills those bins, and the shape differs
    # from bass (monotonic fall) by humping where bass keeps falling.
    "telephone": dict(tone=[0.60, 0.80, 0.80, 0.55, 0.50, 0.50],
                      echo=[0.0]*8, predelay=0.0, drive=0.0, mix=0.0),
    # Two widely spaced taps (0.5 / 8 / 64 ms) — the quefrency eye's target.
    "double":    dict(tone=[0.50]*6,
                      echo=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.8, 0.0],
                      predelay=0.0, drive=0.0, mix=0.0),
    # Dense short comb (0.5-16 ms): many taps, none dominant.
    "comb":      dict(tone=[0.50]*6,
                      echo=[1.0, 1.0, 0.9, 0.8, 0.7, 0.6, 0.0, 0.0],
                      predelay=0.0, drive=0.0, mix=0.0),
    # A BIG HALL and nothing else: taps ONLY at 32/64 ms, behind 40 ms of
    # predelay, no early energy at all. This is the third design of this slot,
    # and each one died for a named reason. The first (moderate taps at every
    # delay, 25 ms predelay) became the set's attractor: 13 of 15 errors on the
    # second Kaggle run pointed AT room — slap_late (9x), comb (2x), bass (2x).
    # An IR with a little of everything has its centroid near the middle of
    # the IR cloud, so any noisy clip lands on it; and the predelay axis was
    # overcrowded (wet 20 ms, room 25 ms, slap_late 30 ms). Now the three are
    # 20 ms apart in start delay AND in different time windows: wet is a dense
    # near-field bed, slap_late is one 16 ms tap, room is late wash only.
    "room":      dict(tone=[0.50, 0.50, 0.50, 0.50, 0.32, 0.28],
                      echo=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.80, 0.70],
                      predelay=0.80, drive=0.0, mix=0.0),
    # Everything at once, and the only IR with BOTH a strong echo bed and a
    # tone peak. drive/mix stay 0 on purpose: the exciter's phase-shifted
    # blend cancelled HF instead of rebuilding it (measured locally).
    "wet":       dict(tone=[0.35, 0.40, 0.60, 0.75, 0.65, 0.60],
                      echo=[1.0, 1.0, 1.0, 0.9, 0.9, 0.8, 0.7, 0.6],
                      predelay=0.40, drive=0.0, mix=0.0),
    # ── drive family: read by the HF-ratio eye ───────────────────────────────
    "exciter":   dict(tone=[0.50]*6, echo=[0.0]*8,
                      predelay=0.0, drive=1.0, mix=1.0),
    # ── tone family: read by LTAS / slope / centre. Each is a different SHAPE,
    #    and none of them touches a frequency where the speaker's F0 moves it.
    "bass":      dict(tone=[0.95, 0.90, 0.55, 0.45, 0.40, 0.40],
                      echo=[0.0]*8, predelay=0.0, drive=0.0, mix=0.0),
    "midcut_air": dict(tone=[0.50, 0.50, 0.20, 0.00, 0.60, 1.00],
                       echo=[0.0]*8, predelay=0.0, drive=0.0, mix=0.0),
    # Low-end CUT, the mirror of bass. Cutting the bottom rather than lifting
    # it matters: bass and dark_pure were the one real confusion left in the
    # set (leave-one-clip-out read dark_pure as bass on 1 of 40). dark_pure cut
    # 9 kHz, which on speech is a near-empty LTAS bin — per-dim z-scoring turned
    # that bin into noise, which is why it also had the largest clip-to-clip
    # spread in the set (29.4). The 100/250 Hz bins are loud on every voice, so
    # 'thin' lands its signature where there is signal to measure.
    "thin":      dict(tone=[0.05, 0.15, 0.45, 0.50, 0.50, 0.50],
                      echo=[0.0]*8, predelay=0.0, drive=0.0, mix=0.0),
}
IR_ORDER = ["slap", "telephone", "double", "comb", "room",
            "wet", "exciter", "bass", "midcut_air", "thin"]

# ── Voices: 2 train (one of each gender) + 1 held (female, unseen) ──────────
TRAIN_GENDERS = ('m', 'f')
HELD_GENDER = 'f'
CLIPS_PER_VOICE = 10
N_WINDOWS_PER_TAKE = 4

CLIP_SEC = 5.0
SR = 48000
CLIP_SAMPLES = int(SR * CLIP_SEC)
RNG_SEED = 42

# ── Metric constants (shared ruler) ─────────────────────────────────────────
LTAS_DIM = 512
LTAS_LOG_SPACED = True
BARK_LOW_HZ = 20.0
BARK_HIGH_HZ = 20000.0
FFT_SIZE = 4096
HOP_SIZE = 1024
CLAP_DIM = 512
METRIC_DIM = 528
ENVELOPE_BANDS = 32
CEPS_N = 13

# ── Training (supervised knob-MSE, fresh — eye dim differs from staged) ─────
HIDDEN_DIM = 128
BATCH_SIZE = 32
LR = 1e-3
EPOCHS = 3000
PATIENCE = 400
RESUME_EVERY = 100

RUN_GATE1 = True
RUN_GATE2 = True
RUN_TRAIN = True
RESUME_FROM = None

# ── Paths (honour a preamble, coerce to Path — see staged/cell_1) ────────────
def _p(name, default):
    return Path(globals()[name]) if name in globals() else Path(default)


INPUT = _p('INPUT', '/kaggle/input')
PRISTINE = _p('PRISTINE', INPUT / 'notebooks/itorousa/daps-pristine')
CLAP_DIR = _p('CLAP_DIR',
              INPUT / 'notebooks/itorousa/bart-and-clap/faurge_models/clap-htsat-unfused')
OUTPUT = _p('OUTPUT', '/kaggle/working')
STEP_DIR = OUTPUT / 'genesis_lit2'
CHECKPOINT_DIR = STEP_DIR / 'checkpoints'
DATA_DIR = STEP_DIR / 'data'
CLAP_CACHE = DATA_DIR / 'clap_cache'
for _d in (STEP_DIR, CHECKPOINT_DIR, DATA_DIR, CLAP_CACHE):
    _d.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
for _n in ('synthesize', 'convolve_clip', 'LATENCY'):
    assert _n in globals(), \
        f"{_n} missing — notebook cell 0 (00_paste.py, vendored synth) did not run"
print("SYNTH (notebook cell 0, vendored from tools/genesis_synth.py):")
print("  synthesize, convolve_clip, LATENCY")
print("  (numpy twin only — training is knob-supervised, no torch twin needed)")
print(f"Device: {device}")
print(f"\nLIT2 — 10 synthetic IRs x 3 voices x {CLIPS_PER_VOICE} clips, "
      f"same-clip pairs, knob labels")
print(f"  train: 2 voices {TRAIN_GENDERS}  held: 1 voice ({HELD_GENDER}, unseen)")
print(f"  gates: confusion={RUN_GATE1} audit={RUN_GATE2} train={RUN_TRAIN}")
for _n in ('PRISTINE', 'CLAP_DIR'):
    _v = globals()[_n]
    print(f"  path {_n:9s} {str(_v)[:70]:70s} exists={_v.exists()}")
