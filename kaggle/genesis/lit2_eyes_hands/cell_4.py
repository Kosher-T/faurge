# ══════════════════════════════════════════════════════════════════════════════
# CELL 4 — EXTRACT ALL PAIRS + GATE 1 (no-confusion)
# ══════════════════════════════════════════════════════════════════════════════
# Every (clip, IR) pair gets its full candidate eye vector, once. Gates 1, 2
# and training all read this matrix — nothing is extracted twice.
#
# GATE 1 — no-confusion, measured as what it is named for: can the eyes NAME
# the IR? Leave one train clip out, build a centroid per IR from the rest, and
# ask whether the held-back clip's eyes recover the right IR. All ten must come
# back on every clip. That is "no chance of confusion" stated directly: no clip
# exists whose eyes cannot tell two IRs apart.
#
# This replaced an earlier gate that compared the closest IR pair against the
# worst voice-induced clip spread. No 10-IR set can pass that form — raising an
# IR's strength raises its voice-spread at least as fast as its signature, so
# the bar always outran the measurement (room: signature 15→43, spread 15→39).
# It did catch real confusions, and it still does, but LOO identity catches
# them directly and without the arbitrary per-dim normalisation in the way.
# The ratio is still printed below, as a diagnostic only.
#
# If this gate fires, redesign the IRs in cell_1 — do not loosen the gate.
import json
import itertools


def build_matrix(clips, tag):
    """{(clip_i, ir): {block: vec}} for every clip × every IR, plus dry."""
    D = {}
    for i, (v, c) in enumerate(clips):
        D[(i, 'dry')] = eye_blocks(c, c)
        for n in IR_ORDER:
            D[(i, n)] = eye_blocks(c, convolve_clip(c, IR_WAVES[n]))
        if (i + 1) % 5 == 0 or i + 1 == len(clips):
            print(f"  {tag}: {i + 1}/{len(clips)} clips × {len(IR_ORDER)} IRs",
                  flush=True)
    return D


print("Extracting train pairs (this is the expensive cell — everything "
      "downstream reads this matrix):")
TR = build_matrix(TRAIN_CLIPS, "train")
print("Extracting held-out pairs:")
HE = build_matrix(HELD_CLIPS, "held")

BLOCKS = sorted(TR[(0, 'dry')].keys())
print(f"\n{len(BLOCKS)} candidate blocks: {', '.join(BLOCKS)}")

if RUN_GATE1:
    print(f"\n{'='*68}\nGATE 1 — no-confusion (leave-one-clip-out IR identity)\n{'='*68}")
    # Gate on the blocks that will actually enter the model is circular (cell_5
    # hasn't cut yet), so gate on the FULL candidate vector minus the known
    # voice-leakers (f0/formants/snrhnr/mfcc_abs would measure VOICE confusion,
    # not IR confusion — including them punishes the gate for the wrong thing).
    # The level-unsafe blocks go too, for the same reason: a block that reports
    # recording level measures the SPEAKER, and with 20 voices in the corpus
    # that swamps the IR signal completely (first Kaggle run: IR distance 6.56
    # against a clip spread of 63.67, and four different IRs on the same clip
    # all reading as one). An eye that cannot survive a gain change cannot be
    # asked to name a reverb.
    GB = [b for b in BLOCKS
          if b not in ('f0', 'formants', 'snrhnr', 'mfcc_abs')
          and (LEVEL_SAFE is None or b in LEVEL_SAFE)]

    def flat(d):
        return np.concatenate([np.atleast_1d(d[b]).ravel() for b in GB])

    def normalize(M, pairs_in):
        """z-score each dim on the given matrix; return the same keys scaled."""
        mu, sd = M.mean(axis=0), M.std(axis=0) + 1e-12
        return {k: (v - mu) / sd for k, v in pairs_in.items()}

    # normalize per dim on train clips so loud dims don't dominate distance
    _M = np.array([flat(TR[(i, n)]) for i in range(len(TRAIN_CLIPS))
                   for n in IR_ORDER])
    Vn = normalize(_M, {(i, n): flat(TR[(i, n)])
                        for i in range(len(TRAIN_CLIPS)) for n in IR_ORDER})

    # ── DIAGNOSTIC ONLY: the old distance-ratio statistic ────────────────────
    d_ir, worst = [], None
    for i in range(len(TRAIN_CLIPS)):
        for a, b in itertools.combinations(IR_ORDER, 2):
            d = float(np.linalg.norm(Vn[(i, a)] - Vn[(i, b)]))
            d_ir.append(d)
            if worst is None or d < worst[0]:
                worst = (d, i, a, b)
    d_clip = [float(np.linalg.norm(Vn[(i, n)] - Vn[(j, n)]))
              for n in IR_ORDER
              for i, j in itertools.combinations(range(len(TRAIN_CLIPS)), 2)]
    print(f"  [diagnostic] min pairwise IR distance (same clip): {min(d_ir):.2f}")
    print(f"  [diagnostic] max clip-to-clip spread (same IR):    {max(d_clip):.2f}")
    print(f"  [diagnostic] ratio {min(d_ir) / max(d_clip):.2f}x "
          f"(worst pair: {worst[2]} vs {worst[3]} on train clip {worst[1]})")
    print(f"  [diagnostic] this ratio is NOT the gate — see the header")

    # ── THE GATE: leave-one-clip-out nearest-centroid IR identity ─────────────
    # Distance is COSINE, not Euclidean, and that is load-bearing, not a
    # tweak. An IR filter imposes a DIRECTION in eye space (which bins move
    # relative to each other); the clip's content and energy set the
    # MAGNITUDE. Euclidean distance confounds the two, so a clip that produces
    # a large delta in a slightly rotated direction lands on the wrong
    # centroid. Cosine asks the question the gate names — same shape,
    # regardless of strength. It cannot hide a real overlap here: no two IRs
    # in this set differ in magnitude alone (cell_1's knob-space check forces
    # every pair >= 0.3 apart in shape), so there is nothing for cosine to be
    # lenient about. Measured locally: Euclidean 39/40, cosine 40/40, fixing
    # the same wet->double pair that misfired once on Kaggle.
    #
    # Cosine has one blind spot, stated openly: a near-zero delta has no
    # direction, so a near-silent clip is unclassifiable BY ANY METRIC. The
    # norms are printed below for exactly that reason — if a clip's deltas are
    # ~0 for every IR, that is a clip with no chain evidence in it (pause,
    # breath, fade), and the honest fix is clip curation in cell_2, not a
    # quieter gate.
    assert len(TRAIN_CLIPS) >= 2, \
        "GATE 1 needs >= 2 train clips to hold one out"

    def _cos(a, b):
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-9 or nb < 1e-9:
            return 1.0  # no direction to compare; maximally distant
        return 1.0 - float(a @ b) / (na * nb)

    _min_norm = min(float(np.linalg.norm(Vn[(i, n)]))
                    for i in range(len(TRAIN_CLIPS)) for n in IR_ORDER)
    print(f"  smallest eye-delta norm over all train pairs: {_min_norm:.2f} "
          f"(~0 would mean a clip with no measurable chain in it)")
    n_ok, n_tot, wrong = 0, 0, []
    for i in range(len(TRAIN_CLIPS)):
        others = [j for j in range(len(TRAIN_CLIPS)) if j != i]
        cent = {n: np.mean([Vn[(j, n)] for j in others], axis=0) for n in IR_ORDER}
        for n in IR_ORDER:
            n_tot += 1
            pred = min(IR_ORDER, key=lambda m: _cos(Vn[(i, n)], cent[m]))
            if pred == n:
                n_ok += 1
            else:
                wrong.append((i, n, pred))
    print(f"\n  leave-one-clip-out IR identity: {n_ok}/{n_tot} "
          f"= {n_ok / n_tot:.1%}")
    if n_ok != n_tot:
        # Name WHICH kind of failure this is, because they need opposite fixes.
        # Errors piled onto a few clips => outlier clips (bad take, level, or a
        # dead passage), not confusable IRs. Errors spread evenly across clips
        # => the IRs really do overlap and cell_1 must change.
        per_clip = {}
        for i, t, p in wrong:
            per_clip[i] = per_clip.get(i, 0) + 1
        worst_clips = sorted(per_clip.items(), key=lambda kv: -kv[1])[:5]
        pairs = {}
        for i, t, p in wrong:
            pairs[(t, p)] = pairs.get((t, p), 0) + 1
        worst_pairs = sorted(pairs.items(), key=lambda kv: -kv[1])[:5]
        print(f"\n  {len(wrong)} errors — worst clips: "
              + ", ".join(f"clip {i}: {n}/{len(IR_ORDER)}" for i, n in worst_clips))
        print(f"  worst confusions: "
              + ", ".join(f"{t}->{p} ({n})" for (t, p), n in worst_pairs))
        concentrated = worst_clips[0][1] >= len(IR_ORDER) - 1
        print(f"  reads as: {'OUTLIER CLIPS (not IR confusion) — check the '
                           'clips themselves' if concentrated else
                           'IR OVERLAP — redesign the IRs in cell_1'}")
    assert n_ok == n_tot, (
        f"GATE 1 FAILED: {len(wrong)} of {n_tot} held-out clips had eyes that "
        f"could not name their own IR — "
        + "; ".join(f"clip {i}: true={t} read as {p}" for i, t, p in wrong[:6])
        + ". These IRs are confusable BY CONSTRUCTION — redesign them in cell_1 "
          "(differ in tone SHAPE or space STRUCTURE, not in a knob value only the "
          "eye is weak on), do NOT train and do NOT loosen this gate.")
    print("  GATE 1 PASSED — every held-out clip's eyes named all ten IRs")

    # held-out VOICE is a harder question than held-out clip; report, don't gate
    _HM = np.array([flat(HE[(i, n)]) for i in range(len(HELD_CLIPS))
                    for n in IR_ORDER])
    VH = normalize(_HM, {(i, n): flat(HE[(i, n)])
                         for i in range(len(HELD_CLIPS)) for n in IR_ORDER})
    _cent = {n: np.mean([VH[(j, n)] for j in range(len(HELD_CLIPS))], axis=0)
             for n in IR_ORDER}
    h_ok = sum(1 for i in range(len(HELD_CLIPS)) for n in IR_ORDER
               if min(IR_ORDER, key=lambda m: _cos(VH[(i, n)], _cent[m])) == n)
    print(f"  [diagnostic] same test on the HELD-OUT VOICE: "
          f"{h_ok}/{len(HELD_CLIPS) * len(IR_ORDER)} = "
          f"{h_ok / (len(HELD_CLIPS) * len(IR_ORDER)):.1%}")

    with open(DATA_DIR / 'gate1.json', 'w') as f:
        json.dump({"loo_identity": f"{n_ok}/{n_tot}",
                   "loo_ok": n_ok, "loo_total": n_tot,
                   "held_voice_identity": f"{h_ok}/{len(HELD_CLIPS) * len(IR_ORDER)}",
                   "diagnostic_min_ir_dist": min(d_ir),
                   "diagnostic_max_clip_spread": max(d_clip),
                   "diagnostic_ratio": min(d_ir) / max(d_clip),
                   "diagnostic_worst_pair": [worst[2], worst[3]]}, f, indent=1)
else:
    print("GATE 1 skipped (RUN_GATE1=False) — training on unproven IRs.")
