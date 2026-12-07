# ══════════════════════════════════════════════════════════════════════════════
# LIT3-5 — CELL 2 — ALL TRAINING CLIPS + SEPARATE LJSPEECH HOLDOUT (LOW RAM)
# ══════════════════════════════════════════════════════════════════════════════
# TWO DISJOINT POOLS, never mixed; a held clip can never reappear in training
# under a different pairing. **MEMORY: we do NOT keep audio in RAM.** Sources
# are lightweight references (recording path + window index); audio_for() reads
# one recording, slices one padded 5 s window, returns it; the recording buffer
# is local and released. With DAPS + full VCTK + LJSpeech this keeps peak RAM
# bounded regardless of corpus size. Only extracted eye vectors accumulate.
#
# `recording` = whole file; `source` = recording + window; disjointness on
# `recording`. PAIRING: no same-speaker restriction; different-sourced A≠B
# (never same source). PADDING: short clips padded with numpy.zeros to 5 s.
import numpy as np
from pathlib import Path

def load_audio_full(path):
    """One recording -> mono float32 at SR; returned buffer is transient."""
    import soundfile as sf
    a, rate = sf.read(str(path), always_2d=True)
    a = a.mean(axis=1).astype(np.float32)
    if rate != SR:
        g = np.gcd(int(rate), SR)
        a = __import__('scipy.signal', fromlist=['resample_poly']).resample_poly(
            a, SR // g, int(rate) // g).astype(np.float32)
    return a

def speaker_of(p):
    p = Path(p); name = p.stem
    if p.parent.name.startswith('p') and p.parent.name[1:].isdigit():
        return p.parent.name                       # VCTK p###
    if '_script' in name:
        return name.split('_script')[0]            # DAPS
    if '-' in name:
        return name.split('-')[0]                  # LJSpeech
    return name

def _window_layout(len_audio, n_windows_max):
    """Return list of start samples for `windows()`, given full length."""
    lead = int(LEAD_IN_SEC * SR); span = len_audio - CLIP_SAMPLES
    if len_audio < CLIP_SAMPLES:
        return None                                # single padded window
    use_lead = lead if span > lead else 0; span2 = span - use_lead
    if n_windows_max <= 1:
        return [use_lead + span2 // 2]
    return [use_lead + int(round(w * span2 / (n_windows_max - 1)))
            for w in range(n_windows_max)]

def _n_windows_available(len_audio, n_windows_max):
    starts = _window_layout(len_audio, n_windows_max)
    if starts is None:
        return 1
    lead = int(LEAD_IN_SEC * SR); span = len_audio - CLIP_SAMPLES
    use_lead = lead if span > lead else 0
    seen = {max(use_lead, min(s, len_audio - CLIP_SAMPLES)) for s in starts}
    return max(1, len(seen))

def _len_audio_samples(path):
    """Estimated output length at SR, without loading samples."""
    try:
        import soundfile as sf
        info = sf.info(str(path))
        sr_in = int(info.samplerate) or SR
        frames = int(info.frames)
        return int(round(frames * SR / sr_in)) if sr_in != SR else frames
    except Exception:
        return CLIP_SAMPLES   # can't tell; assume one window; pad if short

def _slice_one(audio, win_idx, n_windows):
    """One padded 5 s window; audio already mono@SR; does not mutate."""
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < CLIP_SAMPLES:
        w = np.zeros(CLIP_SAMPLES, np.float32); w[:len(audio)] = audio; return w
    lead = int(LEAD_IN_SEC * SR); span = len(audio) - CLIP_SAMPLES
    use_lead = lead if span > lead else 0; span2 = span - use_lead
    if n_windows <= 1:
        s = use_lead + span2 // 2
    else:
        s = use_lead + int(round(win_idx * span2 / (n_windows - 1)))
    s = max(use_lead, min(s, len(audio) - CLIP_SAMPLES))
    chunk = audio[s:s + CLIP_SAMPLES].astype(np.float32).copy()
    if len(chunk) < CLIP_SAMPLES:
        pad = np.zeros(CLIP_SAMPLES, np.float32); pad[:len(chunk)] = chunk; chunk = pad
    return chunk

def audio_for(source):
    """Read source['recording'], return its window source['win_idx']. Transient."""
    audio = load_audio_full(source['recording'])
    return _slice_one(audio, source.get('win_idx', source.get('win', 0)),
                      source.get('n_windows', 1))
    # `audio` (full recording) goes out of scope here; caller holds only `chunk`.

def collect(roots, windows_per_take, corpus_tag, cap=None):
    roots = [Path(r) for r in roots]; wavs = []
    for r in roots:
        if not r.is_dir(): raise FileNotFoundError(f"no such corpus dir: {r}")
        wavs += sorted(r.rglob('*.wav'))
    sources = []
    for p in wavs:
        _rec = str(p.resolve()); sp = speaker_of(p)
        n = _n_windows_available(_len_audio_samples(p), windows_per_take)
        for w_idx in range(n):
            sources.append(dict(source=f"{_rec}#w{w_idx}", recording=_rec, voice=sp,
                                take=None, win=w_idx, win_idx=w_idx, n_windows=n,
                                corpus=corpus_tag))
    if cap is not None and len(sources) > cap:
        rng = np.random.RandomState(RNG_SEED)
        idx = rng.choice(len(sources), size=cap, replace=False)
        sources = [sources[i] for i in sorted(idx)]
    return sources, wavs

TRAIN_SOURCES, _train_wavs = collect(TRAIN_ROOTS, WINDOWS_PER_TAKE, 'train',
                                     cap=MAX_TRAIN_SOURCES)
HELD_SOURCES, _held_wavs = collect([HELD_ROOT], 1, 'held')

_train_paths = {s['recording'] for s in TRAIN_SOURCES}
_held_paths = {s['recording'] for s in HELD_SOURCES}
assert not (_train_paths & _held_paths), (
    f"held clip(s) also in training! {sorted(_train_paths & _held_paths)[:3]}")
assert len({s['source'] for s in TRAIN_SOURCES}) == len(TRAIN_SOURCES)
assert len({s['source'] for s in HELD_SOURCES}) == len(HELD_SOURCES)
assert len(TRAIN_SOURCES) >= 4 and len(HELD_SOURCES) >= 2

SOURCES = TRAIN_SOURCES
_train_voices = sorted({s['voice'] for s in TRAIN_SOURCES})
print(f"TRAIN: {len(_train_wavs)} wavs -> {len(TRAIN_SOURCES)} sources, "
      f"{len(_train_voices)} speakers, roots={[str(r) for r in TRAIN_ROOTS]}")
print(f"HELD (LJSpeech only, never trained, disjoint): {len(_held_wavs)} wavs "
      f"-> {len(HELD_SOURCES)} sources, root={HELD_ROOT}")
print(f"  held ∩ train = ∅ verified ({len(_train_paths)} train, {len(_held_paths)} held); "
      f"RAM: sources hold NO audio; per-pair transient reads")
