# ══════════════════════════════════════════════════════════════════════════════
# CELL 2 — CLIPS AND IR SETS (clips verbatim from lit2_staged; IRs read)
# ══════════════════════════════════════════════════════════════════════════════
# The CLIP half of this cell is lit2_staged's, unchanged, because the s4 eye
# cache is REUSED here and it is keyed on (voice, take, lattice). One changed
# lattice byte and every cached vector silently belongs to different audio.
# That includes the two curation rules rung 1 bought (10 s lead-in guard, one
# CLIP_SWAPS slot): do not "simplify" them.
#
# The IR half is REPLACED. No seeded-random generator here: the roster and its
# labels are READ from the s4 stage's ir_manifest.json in cell_1, and each IR
# wave is re-rendered from its own labels through the vendored synth. Why this
# is not rigging: the labels ARE the truth those checkpoints were trained
# against, and synthesize() is the deterministic twin both rungs used. The
# roster therefore cannot drift from the warm-start weights, because it is the
# very roster that produced them.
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
CLIP_SWAPS = {}   # rung 1 needed one (f6 take 4 lattice 1->2); keeps its slot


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
    TRAIN_VOICES += pick_voices(_g, 1, 'cross')
for _g in HELD_GENDERS:
    HELD_VOICES += pick_voices(_g, 1, 'cross')
assert not set(TRAIN_VOICES) & set(HELD_VOICES), "voice split overlaps!"
print(f"\nTrain voices {TRAIN_VOICES} / held {HELD_VOICES} (UNSEEN)")
TRAIN_CLIPS = clips_for(TRAIN_VOICES, CLIPS_PER_VOICE, "train")
HELD_CLIPS = clips_for(HELD_VOICES, HELD_CLIPS_PER_VOICE, "held-out")
print(f"\n{len(TRAIN_CLIPS)} train clips + {len(HELD_CLIPS)} held clips")

# ══════════════════════════════════════════════════════════════════════════════
# IR RENDERING — roster from cell_1's labels, waves from the vendored synth
# ══════════════════════════════════════════════════════════════════════════════
IR_WAVES = {n: synthesize(IR_KNOBS[n]) for n in IR_ORDER}
HELD_IR_WAVES = {n: synthesize(IR_KNOBS[n]) for n in HELD_IR_ORDER}
# held-eval crosses held clips with the reserved IRs PLUS a sample of SEEN
# IRs — the first 10 of the roster, exactly lit2_staged's choice, which its
# own cache already covers. IR_ORDER there is BASE_ORDER + s1..s4, so the
# first 10 ARE BASE_ORDER[:10]; the slice keeps them identical.
HELD_SEEN_IRS = IR_ORDER[:HELD_SEEN_IR_SAMPLE]
HELD_EVAL_IRS = HELD_IR_ORDER + HELD_SEEN_IRS

LEVEL_PROBE_IR_ORDER = IR_ORDER[:10]   # a property of the eyes, keep it cheap

print(f"\nIR sets (labels read from s4's manifest):")
print(f"  train roster: {len(IR_ORDER)} IRs   reserved held: {len(HELD_IR_ORDER)}")
print(f"  held-eval crosses {len(HELD_EVAL_IRS)} IRs x {len(HELD_CLIPS)} clips "
      f"= {len(HELD_EVAL_IRS) * len(HELD_CLIPS)} pairs (mostly pre-cached)")

_w = IR_WAVES[IR_ORDER[0]]
print(f"  roster sample: {IR_ORDER[:4]} ... wave width {len(_w)} samples")

# every IR must render finite and be peak-normalised by the synth itself
for _n, _w in list(IR_WAVES.items()) + list(HELD_IR_WAVES.items()):
    assert np.all(np.isfinite(_w)), f"IR {_n} rendered non-finite"
    assert abs(float(np.abs(_w).max()) - 1.0) < 1e-6, f"IR {_n} not peak-normalised"

# ── the cross stage manifest: s4's rosters verbatim + this rung's metadata ────
with open(MANIFEST_PATH, 'w') as f:
    json.dump({"stage": f"cross-{STAGE}", "seed": CROSS_SPLIT_SEED,
               "train": _S4_MANIFEST['train'], "held": _S4_MANIFEST['held'],
               "order": IR_ORDER, "held_order": HELD_IR_ORDER,
               "cross": {"aims_per_dry": CROSS_AIMS_PER_DRY,
                         "cross_voice_aims": CROSS_VOICE_AIMS,
                         "irs_per_pair": CROSS_IRS_PER_PAIR,
                         "held_irs_per_pair": CROSS_HELD_IRS_PER_PAIR,
                         "same_take": "banned"}}, f, indent=1)
print(f"\nmanifest → {MANIFEST_PATH}")
