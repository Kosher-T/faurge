# ══════════════════════════════════════════════════════════════════════════════
# CELL 2 — CLIPS AND IR SETS (clips deterministic; IRs seeded-random)
# ══════════════════════════════════════════════════════════════════════════════
# Clip selection is rung 1's, unchanged, including the two curation rules it
# earned: a 10 s lead-in guard past file openings, and an explicit one-off
# CLIP_SWAPS entry. Do not "simplify" either — both were bought with Kaggle
# runs.
#
# The IR set is the new part. Ten hand-placed base IRs carry over from rung 1
# (they are validated; their knob vectors are the reason stage 1 can be
# compared to rung 1 at all). Everything else is drawn from a seeded RNG with
# three rejection rules, each of which exists because of a specific rung-1
# failure:
#
#   MIN_FROM_IDENTITY  IRs close to a straight wire are confusable with EACH
#                      OTHER, not merely similar (scoop/nearflat at 0.78x, and
#                      predelay25 whose signature was 11.5 against 27-41).
#   MIN_GROUP_DEV      an IR that moves only ONE knob group is fragile: a
#                      single 16 ms tap (slap_late) failed on content, and a
#                      single-knob 630 bump (telephone) did the same. Two
#                      groups minimum, so no IR hangs on one weak eye.
#   MIN_PAIR_DIST      knob space is ground truth, unlike any eye-space proxy.
#                      0.15 is deliberately modest — the rung WANTS close IRs,
#                      because resolving near neighbours is the whole exercise.
import itertools
import json
import numpy as np
from pathlib import Path


def load_audio_full(path):
    import soundfile as sf
    a, rate = sf.read(str(path), always_2d=True)
    a = a.mean(axis=1).astype(np.float32)
    if rate != SR:
        g = np.gcd(int(rate), SR)
        a = __import__('scipy.signal', fromlist=['resample_poly']).resample_poly(
            a, SR // g, int(rate) // g).astype(np.float32)
    return a


LEAD_IN_SEC = 10.0
CLIP_SWAPS = {}   # rung 1 needed one (f6 take 4 lattice 1->2); this corpus may
                  # need its own. Same rule: one swap is curation, two is
                  # fitting the gate.


def window_at(audio, which, n_windows):
    span = len(audio) - CLIP_SAMPLES
    if span < 0:
        return None
    lead = int(LEAD_IN_SEC * SR)
    span2 = span - lead
    if span2 < 0:
        return None
    start = lead + (span2 // 2 if n_windows == 1
                    else int(round(which * span2 / (n_windows - 1))))
    return audio[start:start + CLIP_SAMPLES].astype(np.float32)


def speaker_of(path):
    return Path(path).stem.split('_script')[0]


wavs = sorted(list(PRISTINE.rglob('*.wav')))
if not wavs:
    raise FileNotFoundError(f"No .wav files found in {PRISTINE}")
speakers = {}
for p in wavs:
    speakers.setdefault(speaker_of(p), []).append(p)
voices = sorted(speakers)
print(f"Corpus: {len(voices)} voices, {len(wavs)} wavs")

_voice_pools = {}


def pick_voices(prefix, n, tag):
    pool = sorted([v for v in voices if v.startswith(prefix)])
    used = _voice_pools.setdefault(prefix, [])
    pool = [v for v in pool if v not in used]
    assert len(pool) >= n, (
        f"only {len(pool)} unused {prefix!r} voice(s), need {n}")
    _voice_pools[prefix] = used + pool[:n]
    return pool[:n]


def clips_for(voice_list, n_each, tag):
    """n_each DISTINCT clips per voice: takes × offsets cross-product. Guards:
    >= 2 takes (one recording re-cut is not two recordings); enough
    combinations; resulting arrays actually differ."""
    out = []
    for v in voice_list:
        takes = sorted(speakers[v])
        assert len(takes) >= 2, (
            f"voice {v} holds {len(takes)} take(s), need >=2 — otherwise the "
            "clips are one recording re-cut, not different recordings.")
        n_win = max(N_WINDOWS_PER_TAKE, -(-n_each // len(takes)))
        combos = len(takes) * n_win
        assert combos >= n_each, (
            f"voice {v}: {len(takes)} takes × {n_win} offsets = {combos}, "
            f"need {n_each} — lower the request or add takes.")
        _audio = {t.name: load_audio_full(t) for t in takes}
        _short = [n for n, a in _audio.items()
                  if len(a) - CLIP_SAMPLES - int(LEAD_IN_SEC * SR)
                  < n_win * CLIP_SAMPLES]
        assert not _short, (
            f"voice {v}: takes {_short[:3]} too short for {n_win} windows "
            f"past a {LEAD_IN_SEC:.0f}s lead-in guard.")
        clips = []
        for i in range(n_each):
            t_idx, w = i % len(takes), i // len(takes)
            if (v, t_idx, w) in CLIP_SWAPS:
                w = CLIP_SWAPS[(v, t_idx, w)]
                assert 0 <= w < n_win, f"swap lattice {w} outside 0..{n_win-1}"
                print(f"  {tag} {v}: SWAP take {t_idx} lattice "
                      f"{i // len(takes)} -> {w} (explicit)")
            a = window_at(_audio[takes[t_idx].name], w, n_win)
            assert a is not None, f"voice {v}: take too short for a clip"
            clips.append((v, a, t_idx, w))
        _arr = np.array([c for _, c, _, _ in clips])
        assert len(np.unique(_arr, axis=0)) == len(clips), (
            f"voice {v}: layout collapsed to duplicates")
        print(f"  {tag} {v}: {len(takes)} takes × {n_win} offsets, "
              f"using {len(clips)} (lead-in guard {LEAD_IN_SEC:.0f}s)")
        out += clips
    return out


TRAIN_VOICES, HELD_VOICES = [], []
for _g in TRAIN_GENDERS:
    TRAIN_VOICES += pick_voices(_g, 1, 'staged')
for _g in HELD_GENDERS:
    HELD_VOICES += pick_voices(_g, 1, 'staged')
assert not set(TRAIN_VOICES) & set(HELD_VOICES), "voice split overlaps!"
print(f"\nTrain voices {TRAIN_VOICES} / held {HELD_VOICES} (UNSEEN)")
TRAIN_CLIPS = clips_for(TRAIN_VOICES, CLIPS_PER_VOICE, "train")
HELD_CLIPS = clips_for(HELD_VOICES, HELD_CLIPS_PER_VOICE, "held-out")
print(f"\n{len(TRAIN_CLIPS)} train clips + {len(HELD_CLIPS)} held clips")

# ══════════════════════════════════════════════════════════════════════════════
# IR SETS — rung 1's ten, then seeded-random additions, plus reserved held IRs
# ══════════════════════════════════════════════════════════════════════════════
BASE_IRS = {
    "slap":      dict(tone=[0.50, 0.50, 0.50, 0.68, 0.58, 0.52],
                      echo=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                      predelay=0.0, drive=0.0, mix=0.0),
    "telephone": dict(tone=[0.60, 0.80, 0.80, 0.55, 0.50, 0.50],
                      echo=[0.0] * 8, predelay=0.0, drive=0.0, mix=0.0),
    "double":    dict(tone=[0.50] * 6,
                      echo=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.8, 0.0],
                      predelay=0.0, drive=0.0, mix=0.0),
    "comb":      dict(tone=[0.50] * 6,
                      echo=[1.0, 1.0, 0.9, 0.8, 0.7, 0.6, 0.0, 0.0],
                      predelay=0.0, drive=0.0, mix=0.0),
    "room":      dict(tone=[0.50, 0.50, 0.50, 0.50, 0.32, 0.28],
                      echo=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.80, 0.70],
                      predelay=0.80, drive=0.0, mix=0.0),
    "wet":       dict(tone=[0.35, 0.40, 0.60, 0.75, 0.65, 0.60],
                      echo=[1.0, 1.0, 1.0, 0.9, 0.9, 0.8, 0.7, 0.6],
                      predelay=0.40, drive=0.0, mix=0.0),
    "exciter":   dict(tone=[0.50] * 6, echo=[0.0] * 8,
                      predelay=0.0, drive=1.0, mix=1.0),
    "bass":      dict(tone=[0.95, 0.90, 0.55, 0.45, 0.40, 0.40],
                      echo=[0.0] * 8, predelay=0.0, drive=0.0, mix=0.0),
    "midcut_air": dict(tone=[0.50, 0.50, 0.20, 0.00, 0.60, 1.00],
                       echo=[0.0] * 8, predelay=0.0, drive=0.0, mix=0.0),
    "thin":      dict(tone=[0.05, 0.15, 0.45, 0.50, 0.50, 0.50],
                      echo=[0.0] * 8, predelay=0.0, drive=0.0, mix=0.0),
}
BASE_ORDER = list(BASE_IRS)


def _knob(d):
    return np.array([float(v) for v in d["tone"]] + [float(v) for v in d["echo"]] +
                    [float(d["predelay"]), float(d["drive"]), float(d["mix"]),
                     float(d.get("tail_level", 0.0)), float(d.get("t60", 0.0))],
                    dtype=np.float64)


def _groups(k):
    """The four knob groups, for the 'move at least two' rejection rule.
    The exciter needs BOTH drive and mix to do anything, so its group score is
    the min of the two — a drive-only IR is a no-op and must not qualify."""
    return dict(
        tone=float(np.max(np.abs(k[:6] - 0.5))),
        echo=float(np.max(k[6:14])),
        delay=float(k[14]),
        drive=float(min(k[15], k[16])),
    )


_rng = np.random.RandomState(IR_SEED)
_accepted = {n: _knob(d) for n, d in BASE_IRS.items()}   # ground truth to stay clear of


def _try_draw(n_draw=4000):
    """Draw one acceptable IR knob vector, or None. Rejection sampling on three
    rules; deterministic given IR_SEED."""
    for _ in range(n_draw):
        k = _rng.uniform(0.02, 0.98, size=N_KNOBS)
        if _rng.rand() < TAIL_OFF_P:
            k[17] = k[18] = 0.0
        if np.max(np.abs(k - IDENTITY)) < MIN_FROM_IDENTITY:
            continue
        g = _groups(k)
        if sum(1 for v in g.values() if v >= MIN_GROUP_DEV) < 2:
            continue
        if any(np.max(np.abs(k - v)) < MIN_PAIR_DIST for v in _accepted.values()):
            continue
        return k
    return None


def _name_vec(k):
    return dict(
        tone=[float(x) for x in k[:6]],
        echo=[float(x) for x in k[6:14]],
        predelay=float(k[14]), drive=float(k[15]), mix=float(k[16]),
        tail_level=float(k[17]), t60=float(k[18]))


# ── 1. reserved held-out IRs — drawn FIRST so training IRs keep clear of them ─
HELD_IRS = {}
for _i in range(N_HELD_IRS):
    _k = _try_draw()
    assert _k is not None, f"could not draw held IR {_i}"
    _n = f"held_{_i:02d}"
    HELD_IRS[_n] = _name_vec(_k)
    _accepted[_n] = _k

# ── 2. staged training additions — cumulative, and the SAME set at every stage ─
# Stage N uses BASE + additions[1..N]. Drawing them all now (not per stage)
# keeps the IR set fixed across stages: stage 2 must extend stage 1, not
# re-roll the dice and become a different experiment.
STAGED_IRS = {}
_n_new = 0
for _s in sorted(STAGE_NEW_IRS):
    for _ in range(STAGE_NEW_IRS[_s]):
        _k = _try_draw()
        assert _k is not None, f"could not draw new IR {_n_new}"
        _nm = f"s{_s}_{_:02d}"
        STAGED_IRS[_nm] = _name_vec(_k)
        _accepted[_nm] = _k
        _n_new += 1

IRS = dict(BASE_IRS)
for _s in sorted(STAGE_NEW_IRS):
    for _ in range(STAGE_NEW_IRS[_s]):
        _nm = f"s{_s}_{_:02d}"
        if _s <= STAGE:
            IRS[_nm] = STAGED_IRS[_nm]
IR_ORDER = BASE_ORDER + [n for n in STAGED_IRS if n in IRS]
HELD_IR_ORDER = list(HELD_IRS)
# held-eval crosses held clips with the reserved IRs PLUS a sample of SEEN
# IRs, so cell_7 can quote the unseen-IRs vs seen-IRs gap on the same clips.
HELD_SEEN_IRS = BASE_ORDER[:HELD_SEEN_IR_SAMPLE]
HELD_EVAL_IRS = HELD_IR_ORDER + HELD_SEEN_IRS

# the probe is a property of the eyes, not of any IR — keep it cheap
LEVEL_PROBE_IR_ORDER = IR_ORDER[:10]

print(f"\nIR sets:")
print(f"  base (rung 1, validated): {len(BASE_ORDER)}")
print(f"  new this stage: +{STAGE_NEW_IRS.get(STAGE, 0)}"
      f"  (generated so far {sum(STAGE_NEW_IRS[s] for s in range(1, STAGE+1))})"
      f"  -> {len(IR_ORDER)} train IRs total")
print(f"  reserved held-out IRs: {len(HELD_IR_ORDER)} (never trained)")
print(f"  held-eval crosses {len(HELD_EVAL_IRS)} IRs x {len(HELD_CLIPS)} clips "
      f"= {len(HELD_EVAL_IRS) * len(HELD_CLIPS)} pairs")
print(f"  train pairs: {len(IR_ORDER)} x {len(TRAIN_CLIPS)} = "
      f"{len(IR_ORDER) * len(TRAIN_CLIPS)}")


def ir_knobs(name):
    _d = IRS[name] if name in IRS else HELD_IRS[name]
    return np.array([float(v) for v in _d["tone"]] +
                    [float(v) for v in _d["echo"]] +
                    [float(_d["predelay"]), float(_d["drive"]),
                     float(_d["mix"]),
                     float(_d.get("tail_level", 0.0)),
                     float(_d.get("t60", 0.0))], dtype=np.float32)


IR_WAVES = {n: synthesize(ir_knobs(n)) for n in IR_ORDER}
HELD_IR_WAVES = {n: synthesize(ir_knobs(n)) for n in HELD_IR_ORDER}

print(f"\n{len(IR_ORDER)} train IRs + {len(HELD_IR_ORDER)} reserved rendered:")
_all = sorted(set(list(IR_WAVES) + list(HELD_IR_WAVES)))
for _n in _all[:4] + ['...'] + _all[-3:]:
    if _n == '...':
        print("   ...")
        continue
    _d = IRS[_n] if _n in IRS else HELD_IRS[_n]
    _w = IR_WAVES[_n] if _n in IR_WAVES else HELD_IR_WAVES[_n]
    print(f"  {_n:9s} tone {[round(v * 24 - 12, 1) for v in _d['tone']]}  "
          f"predelay {_d['predelay'] * 50:.0f}ms  drive {_d['drive']:.2f}  "
          f"IR {len(_w)} samples")

# every IR must render finite and be peak-normalised by the synth itself
for _n, _w in list(IR_WAVES.items()) + list(HELD_IR_WAVES.items()):
    assert np.all(np.isfinite(_w)), f"IR {_n} rendered non-finite"
    assert abs(float(np.abs(_w).max()) - 1.0) < 1e-6, f"IR {_n} not peak-normalised"

with open(MANIFEST_PATH, 'w') as f:
    json.dump({"stage": STAGE, "seed": IR_SEED, "train": IRS,
               "held": HELD_IRS, "order": IR_ORDER,
               "held_order": HELD_IR_ORDER}, f, indent=1)
print(f"\nIR manifest → {MANIFEST_PATH}")