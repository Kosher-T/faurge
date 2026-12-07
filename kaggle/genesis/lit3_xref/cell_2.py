# ══════════════════════════════════════════════════════════════════════════════
# LIT3-XREF — CELL 2 — EVERY DAPS CLIP -> A POOL OF 5 s SOURCES
# ══════════════════════════════════════════════════════════════════════════════
# "make full use of all DAPS clips we have access to": we load EVERY .wav under
# PRISTINE, cut it into up to WINDOWS_PER_TAKE 5 s windows spread across its
# length (a few seconds of lead-in skipped), and keep every window that is
# complete. One source = one window from one recording; `source` tags the
# recording so a pair can require A and B from DIFFERENT sources.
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

def speaker_of(path):
    return Path(path).stem.split('_script')[0]

wavs = sorted(PRISTINE.rglob('*.wav'))
if not wavs:
    raise FileNotFoundError(f"No .wav files found in {PRISTINE}")

def windows(audio, n_windows):
    """up to n_windows complete 5 s windows, spread, past a lead-in guard."""
    lead = int(LEAD_IN_SEC * SR)
    span = len(audio) - CLIP_SAMPLES - lead
    if span < 0:
        return []
    if n_windows <= 1:
        starts = [lead + span // 2]
    else:
        starts = [lead + int(round(w * span / (n_windows - 1)))
                  for w in range(n_windows)]
    out, seen = [], set()
    for s in starts:
        s = max(lead, min(s, len(audio) - CLIP_SAMPLES))
        if s in seen:
            continue
        seen.add(s)
        out.append(audio[s:s + CLIP_SAMPLES].astype(np.float32))
    return out

SOURCES = []          # dicts: audio, source, voice, take, rec
_by_voice = {}
for p in wavs:
    v = speaker_of(p)
    _by_voice.setdefault(v, []).append(p)

_nrec = 0
for v in sorted(_by_voice):
    for t_idx, p in enumerate(sorted(_by_voice[v])):
        _nrec += 1
        audio = load_audio_full(p)
        for w_idx, a in enumerate(windows(audio, WINDOWS_PER_TAKE)):
            SOURCES.append(dict(audio=a, source=str(p), voice=v,
                                take=t_idx, win=w_idx, rec=_nrec))

_voices = sorted(_by_voice)
print(f"Corpus: {len(_voices)} voices, {len(wavs)} wavs, "
      f"{len(SOURCES)} 5 s sources (use ALL)")
assert len(SOURCES) >= 4, "need at least 4 distinct 5 s sources"
print(f"  voices: {_voices}")
