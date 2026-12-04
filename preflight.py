#!/usr/bin/env python3
"""
preflight.py -- run before committing GPU-hours to a long job.

    python preflight.py           # all checks
    python preflight.py --quick   # skip model construction (stages 6-8b)
"""
import argparse, os, sys, traceback

OK, BAD, WARN = "  [ok]  ", "  [FAIL]", "  [warn]"
_fail = []


def check(name):
    def deco(fn):
        def wrapped(*a, **k):
            print(f"\n--- {name} ---")
            try:
                fn(*a, **k)
            except Exception as e:
                _fail.append(name)
                print(f"{BAD} {type(e).__name__}: {e}")
                if os.environ.get('PREFLIGHT_TRACE'):
                    traceback.print_exc()
        return wrapped
    return deco


@check("1. environment")
def env():
    import torch
    print(f"{OK} torch {torch.__version__}")
    if not torch.__version__.startswith('2.6'):
        print(f"{WARN} expected torch 2.6.x -- every earlier run used 2.6.0+cu124; "
              f"attention kernels can differ between versions")
    assert torch.cuda.is_available(), "no CUDA device (this codebase needs a CUDA GPU)"
    p = torch.cuda.get_device_properties(0)
    print(f"{OK} {p.name}, {p.total_memory / 2**30:.1f} GB")
    import numpy as np; print(f"{OK} numpy {np.__version__}")
    import timm;        print(f"{OK} timm {timm.__version__}")

    import config as C
    from hypersl_bridge import BothAttn
    y = BothAttn(channels=128, token_num=C.SPE_GROUP_TOKENS, use_residual=True,
                 nhead=C.ATTN_HEADS, ff_mult=C.ATTN_FF_MULT, use_pos=C.ATTN_POS_EMB,
                 spe_tokens=C.SPE_TOKENS, spe_lift_dim=C.SPE_LIFT_DIM
                 ).cuda()(torch.randn(2, 128, 9, 9).cuda())
    print(f"{OK} BothAttn forward on GPU -> {tuple(y.shape)} ({C.bridge_desc()})")
    assert 'm_ssm' not in sys.modules, "m_ssm got imported -- it should not be"


@check("2. config + files on disk")
def files():
    import config as C
    print(f"{OK} {C.summary()}")
    d = C.dataset()
    for label, p in [('HyperSL ckpt', C.HYPERSL_CKPT),
                     ('Chikusei imdb', C.CHIKUSEI_IMDB),
                     ('target data', d['data_path']),
                     ('target labels', d['label_path']),
                     ('target waves', d['wave_path']),
                     ('source waves', C.chikusei()['wave_path'])]:
        if not os.path.exists(p):
            extra = ("\n         Build it once with: python prepare_chikusei.py"
                     if 'imdb' in label else "")
            raise FileNotFoundError(f"{label} not found: {p}{extra}")
        sz = os.path.getsize(p)
        unit = f"{sz/2**30:.2f} GB" if sz > 2**30 else f"{sz/2**20:.1f} MB"
        print(f"{OK} {label}: {unit}")


@check("3. .mat keys, shape and axis order")
def matkeys():
    import scipy.io as sio, numpy as np, config as C
    d = C.dataset()
    mat = sio.loadmat(d['data_path'])
    keys = [k for k in mat if not k.startswith('__')]
    print(f"{OK} {os.path.basename(d['data_path'])}: keys={keys}")
    key = d['data_key'] or (keys[0] if len(keys) == 1 else None)
    if key is None:
        raise KeyError(f"ambiguous data_key; set it in config.DATASETS")
    cube = mat[key]
    print(f"{OK} cube '{key}': {cube.shape}, axis={d['axis']}")
    bands = cube.shape[0] if d['axis'] == 'chw' else cube.shape[-1]
    if bands != d['channels']:
        raise ValueError(f"{bands} bands in file vs {d['channels']} in config")
    print(f"{OK} band count matches config: {bands}")

    lm = sio.loadmat(d['label_path'])
    lkeys = [k for k in lm if not k.startswith('__')]
    lkey = d['label_key'] or (lkeys[0] if len(lkeys) == 1 else None)
    gt = lm[lkey]
    n_cls = len(np.unique(gt)) - 1
    print(f"{OK} gt '{lkey}': {gt.shape}, {n_cls} classes (config: {d['classes']})")
    if n_cls != d['classes']:
        print(f"{WARN} class count differs from config")
    sp = cube.shape[1:] if d['axis'] == 'chw' else cube.shape[:2]
    if tuple(sp) != tuple(gt.shape):
        raise ValueError(f"cube spatial {tuple(sp)} vs gt {gt.shape} -- axis wrong?")

    # The split rules name classes by 1-indexed GT label. If the class table
    # in config.SPLIT_RULES does not describe THIS file, every family
    # membership (e.g. KSC Family A = {3,4,6,7}) points at the wrong classes.
    if C.TARGET in getattr(C, 'SPLIT_RULES', {}):
        meta = C.SPLIT_RULES[C.TARGET]['class_meta']
        counts = np.bincount(gt.ravel().astype(np.int64), minlength=d['classes'] + 1)
        bad = [(k, v[0], v[1], int(counts[k])) for k, v in sorted(meta.items())
               if int(counts[k]) != v[1]]
        if bad:
            raise ValueError("SPLIT_RULES class table does not match the GT file: "
                             + "; ".join(f"{k}:{nm} table {n} vs gt {g}"
                                         for k, nm, n, g in bad))
        print(f"{OK} SPLIT_RULES class table matches GT pixel counts "
              f"({sum(v[1] for v in meta.values())} labelled px, "
              f"{len(meta)} classes)")


@check("4. real wavelengths: files, band counts, calibrated range")
def waves():
    import numpy as np, config as C
    d = C.dataset()
    # config.wavelengths() raises on a missing file, a wrong count, non-finite
    # values, micrometre units, or a range that is not the calibrated one.
    # There is no placeholder/linear fallback anywhere to fall back to.
    tw, sw = C.target_wavelengths(), C.source_wavelengths()
    assert len(tw) == d['channels'], f"{len(tw)} wavelengths vs {d['channels']} bands"
    assert len(sw) == C.CHIKUSEI['channels'], f"source has {len(sw)}, Chikusei is 128"
    for tag, w, meta in (('target', tw, d), ('source', sw, C.CHIKUSEI)):
        lo, hi = meta['wave_range']
        dips = int((np.diff(w) < 0).sum())
        print(f"{OK} {tag} {len(w)} bands {w.min():.2f}-{w.max():.2f} nm "
              f"(calibration {lo:.2f}-{hi:.2f}), first {np.round(w[:3], 2).tolist()}, "
              f"last {np.round(w[-2:], 2).tolist()}"
              + (f", {dips} spectrometer-overlap step(s)" if dips else ""))
        # Informational only: a perfectly uniform grid is what a synthetic
        # placeholder looks like, but a real header CAN be uniform, so this
        # does not fail -- the calibrated-range check above is the hard gate.
        if np.allclose(w, np.linspace(w[0], w[-1], len(w)), rtol=0, atol=1e-6):
            print(f"{WARN} {tag} grid is exactly uniform -- confirm "
                  f"{meta['wave']} came from the sensor calibration file")
    n = int((sw < 400).sum())
    if n:
        print(f"{WARN} {n} source bands below 400 nm -- outside HyperSL's pretrained "
              f"encoding support; clamped to 400 nm at model construction")


@check("4b. IR/R split for this seed passes every validation step")
def split():
    import config as C, split_rules
    d = C.dataset()
    seed = C.SEEDS[C.SEED_INDEX]
    ir, r, rep = split_rules.build_valid_split(
        seed, target=C.TARGET, class_num=d['classes'],
        ir_task=d['ir_task'], r_task=d['r_task'])
    for line in rep:
        print(f"{OK} {line}")
    # build_valid_split validates internally; re-assert here so this stage
    # fails loudly if that ever stops being true.
    bad = split_rules.validate_split(ir, r, C.TARGET, d['ir_task'], d['r_task'],
                                     strict=False)
    assert not bad, "; ".join(bad)
    print(f"{OK} split legal for SEED_INDEX={C.SEED_INDEX} (seed {seed})")
    print(f"{OK} seed list {C.SEEDS} (config.SEEDS)")
    _dup = sorted({s for s in C.SEEDS if C.SEEDS.count(s) > 1})
    if _dup:
        print(f"{WARN} repeated seed value(s) {_dup}: a repeated value repeats the "
              f"whole run (split, pixels, init, episodes)")
    print(f"{OK} seed folder {os.path.basename(C.checkpoints_path())} "
          f"(names carry the seed value {C.seed_tag()!r})")

    # The whole seed list, so an infeasible rule table is caught now and not
    # on seed 7 three days from now. One line per seed: R set + every step.
    for i, sv in enumerate(C.SEEDS):
        a, b, rp = split_rules.build_valid_split(sv, target=C.TARGET,
                                                 class_num=d['classes'],
                                                 ir_task=d['ir_task'],
                                                 r_task=d['r_task'])
        steps = split_rules.checklist(a, b, C.TARGET, d['ir_task'], d['r_task'])
        failed = [st for st, _, ok, _ in steps if not ok]
        assert not failed, f"SEED_INDEX {i} (seed {sv}) fails {failed}"
        print(f"{OK}   SEED_INDEX {i} seed {sv:>5}  R {sorted(c + 1 for c in b)}  "
              f"'raw draw'  "
              f"steps {'/'.join(st.split()[-1] for st, *_ in steps)} PASS")
    print(f"{OK} all {len(C.SEEDS)} configured seeds yield a legal split")


@check("4c. checkpoint policy is coherent with the episode budget")
def ckpt_policy():
    import config as C, ckpt as K
    assert C.CKPT_METRIC in K.BestCheckpoint.METRICS, C.CKPT_METRIC
    print(f"{OK} metric {C.CKPT_METRIC}: {K.BestCheckpoint.METRICS[C.CKPT_METRIC]}")
    if C.CKPT_METRIC != 'source_R':
        print(f"{WARN} {C.CKPT_METRIC} is scored against TARGET ground truth -- "
              f"best-of-N selection on it is optimistically biased. Use the same "
              f"metric on every arm and report BEST vs LAST from the log.")

    n_eval = C.EPISODES // C.TEST_EVERY + 1     # episode 1, then every TEST_EVERY
    assert not hasattr(C, 'CKPT_MIN_EPISODE'), (
        "config.py still defines CKPT_MIN_EPISODE -- this codebase has no "
        "checkpoint gate; use the matching config.py")
    print(f"{OK} no gate: every evaluation can be selected (episode 1, then every "
          f"{C.TEST_EVERY} to {C.EPISODES}) -> {n_eval} evaluations")
    assert not hasattr(C, 'CKPT_PATIENCE'), (
        "config.py still defines CKPT_PATIENCE -- this codebase has no early "
        "stopping; use the matching config.py")
    assert C.EPISODES % C.TEST_EVERY == 0, (C.EPISODES, C.TEST_EVERY)
    print(f"{OK} no early stopping -- every seed runs the full "
          f"{C.EPISODES}-episode budget; best {C.CKPT_METRIC} over all "
          f"{n_eval} evaluations is kept")

    print(f"{OK} disk: 3 checkpoint copies per seed (live/, best/, stage1<i>__*)")


@check("4d. classification-map writer (PDF) on a synthetic scene")
def classmaps():
    import config as C, classmap
    # Same index logic as get_train_test_loader(): placement through RandPerm,
    # padding crop, OA from the maps, and a reordered prediction vector refused.
    out = classmap.selftest(verbose=False)
    print(f"{OK} GT / IR / R / ALL + overview PDFs written and re-drawn from npz ({out})")
    d = C.dataset()
    assert d['classes'] < len(classmap.PALETTE), (
        f"{C.TARGET} has {d['classes']} classes, palette holds {len(classmap.PALETTE) - 1}")
    names = classmap.class_names(C.TARGET, d['classes'])
    print(f"{OK} {C.TARGET}: {d['classes']} classes have colours; legend names "
          f"{'from classmap.CLASS_NAMES' if not names[0].startswith('Class ') else 'generic'}")
    print(f"{OK} Stage 2 writes them to {C.RESULT_ROOT}/maps/<target>_seed<i>_<run label>_rng-*_km-*/")


@check("5. HyperSL checkpoint loads into the frozen encoder")
def ckpt():
    import config as C
    from hypersl_bridge import HyperSLEncoder
    enc = HyperSLEncoder(embedding_dim=256, encoder_depth=8, num_heads=8)
    missing, _ = enc.load_pretrained(C.HYPERSL_CKPT)
    assert not missing, f"{len(missing)} missing keys -> wrong preset for this checkpoint"
    print(f"{OK} clean load, {sum(p.numel() for p in enc.parameters()) / 1e6:.2f} M params")


@check("6. model constructs, optimizer wiring correct")
def model():
    import numpy as np, config as C
    from model.wgca_cdzs import ZSDAModel
    d = C.dataset()
    m = ZSDAModel(C.TARGET, d['ir_task'], d['r_task'],
                  IR_list=list(range(d['ir_task'])),
                  R_list=list(range(d['ir_task'], d['ir_task'] + d['r_task'])),
                  T_r_data=np.random.rand(20, d['channels'], 9, 9).astype(np.float32),
                  T_r_labels=np.zeros(20, dtype=np.int64),
                  adj_lists=None, path=C.checkpoints_path())
    assert {'bridge', *C.F_DI_DISCRIMINATORS} <= set(m.model_names), m.model_names
    assert 'D_DI' not in m.model_names, m.model_names
    assert m.adv_mode == C.ADV_MODE == 'cond_entropy', (m.adv_mode, C.ADV_MODE)
    print(f"{OK} model_names {m.model_names} (ADV_MODE={C.ADV_MODE})")
    # The sequence stages that will train: ATTN_STAGES x BothAttn with
    # config's SpeAttn tokens, and no m_ssm. Read off the built model.
    assert m.netbridge.backbone == C.SEQ_BACKBONE == 'transformer', m.netbridge.backbone
    _stages = [type(s).__name__ for s in m.netbridge.mamba]
    assert _stages == ['BothAttn'] * C.ATTN_STAGES, (_stages, C.ATTN_STAGES)
    _spe = {type(s.spe_attn).__name__ for s in m.netbridge.mamba}
    _want = {'feature': 'SpeAttnFeat', 'group': 'SpeAttn'}[C.SPE_TOKENS]
    assert _spe == {_want}, (_spe, C.SPE_TOKENS)
    assert 'm_ssm' not in sys.modules, "m_ssm got imported -- it should not be"
    print(f"{OK} backbone {C.SEQ_BACKBONE}: {len(_stages)} x BothAttn, spectral {_want} "
          f"({C.bridge_desc()}), "
          f"{sum(p.numel() for p in m.netbridge.mamba.parameters()):,} params | "
          f"seed dir {os.path.basename(C.checkpoints_path())} | m_ssm not imported")
    # __init__ installed the real calibrated wavelengths; confirm they are
    # exactly config's arrays (after the <400 nm clamp) and nothing else.
    import torch
    for tag, w, ref in (('source', m._wave_source, C.source_wavelengths()),
                        ('target', m._wave_target, C.target_wavelengths())):
        ref_t = torch.as_tensor(ref, dtype=torch.float32).clamp(min=400.0)
        assert torch.equal(w.cpu(), ref_t), f"{tag} wavelengths on the model != config"
        print(f"{OK} model {tag} wavelengths == config ({w.numel()} bands, "
              f"{w.min():.2f}-{w.max():.2f} nm after clamp)")
    m.load_hypersl_checkpoint(C.HYPERSL_CKPT)
    m.verify_optimizer_wiring()
    globals()['_m'] = m


@check("7. one real training step; gradient reaches proj + sequence stages, not the encoder; "
       "f_di adversary matches ADV_MODE")
def gradflow():
    m = globals().get('_m')
    if m is None:
        raise RuntimeError("stage 6 did not complete")
    m.verify_bridge_trains(batch=2)
    m.verify_adversary()


@check("8. peak memory at the configured episode size")
def mem():
    import torch, config as C
    m = globals().get('_m')
    if m is None:
        raise RuntimeError("stage 6 did not complete")
    d = C.dataset()
    B = C.NUM_PER_CLASS * d['ir_task']
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        m.netbridge(torch.rand(B, d['channels'], 9, 9).cuda(), m._wave_target)
    peak = torch.cuda.max_memory_allocated() / 2**30
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"{OK} B={B} ({B * 81} px) chunk={C.CHUNK_SIZE} -> peak {peak:.2f} / {total:.1f} GB")
    if peak > 0.6 * total:
        print(f"{WARN} >60% of VRAM on the forward alone; lower CHUNK_SIZE in config.py")


@check("8b. one full-size training step: peak GPU memory and time per episode")
def train_mem():
    """
    v3. Stage 8 measures a no-grad forward; training also keeps every
    activation for backward, and with SPE_TOKENS='feature' the spectral
    branch holds 128 tokens per pixel instead of 8. So run one real update()
    at the real episode size -- NUM_PER_CLASS patches per class for irt_s,
    irt_t (IR classes) and rt_s (R classes), on cached-embedding input exactly
    as the training loop feeds it -- and report the peak. Runs on the
    throwaway preflight model (stage 7 already stepped it).
    """
    import time, torch, config as C
    m = globals().get('_m')
    if m is None:
        raise RuntimeError("stage 6 did not complete")
    d = C.dataset()
    n_ir, n_r = C.NUM_PER_CLASS * d['ir_task'], C.NUM_PER_CLASS * d['r_task']
    D = m.netbridge.hypersl_dim
    dev = m.device

    def episode():
        g = lambda n: torch.randn(n, 9, 9, D, device=dev)
        lab = lambda n, k: torch.randint(0, k, (n,), device=dev)
        m.set_cached_input(g(n_ir), lab(n_ir, d['ir_task']),
                           g(n_ir), lab(n_ir, d['ir_task']),
                           g(n_r), lab(n_r, d['r_task']))

    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        episode(); m.update()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**30
        t = time.perf_counter()
        for _ in range(3):
            episode(); m.update()
        torch.cuda.synchronize()
        sec = (time.perf_counter() - t) / 3
    except torch.cuda.OutOfMemoryError as e:
        raise RuntimeError(
            f"OUT OF MEMORY on one training step ({2 * n_ir + n_r} patches, "
            f"{C.bridge_desc()}). Stage 1 would crash on its first episode. "
            f"Options: SPE_LIFT_DIM 16 -> 8 in config.py (halves the spectral "
            f"activations), or a GPU with more memory. ({e})")
    finally:
        m.pop_adv_stats()
    print(f"{OK} {2 * n_ir + n_r} patches ({n_ir} irt_s + {n_ir} irt_t + {n_r} rt_s), "
          f"{C.bridge_desc()}: peak {peak:.2f} / {total:.1f} GB, "
          f"{sec:.2f} s per update()")
    print(f"{OK} -> about {sec * C.EPISODES / 3600:.1f} h of training steps for "
          f"{C.EPISODES} episodes (evaluation every {C.TEST_EVERY} comes on top)")
    if peak > 0.85 * total:
        print(f"{WARN} peak is >85% of VRAM: fragmentation or a larger class split "
              f"could push a real episode over. Consider SPE_LIFT_DIM = 8.")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    env(); files(); matkeys(); waves(); split(); ckpt_policy(); classmaps(); ckpt()
    if not a.quick:
        model(); gradflow(); mem(); train_mem()

    print("\n" + "=" * 60)
    if _fail:
        print("PREFLIGHT FAILED:", ", ".join(_fail))
        print("Do not start a long run until these pass.")
        sys.exit(1)
    print("PREFLIGHT PASSED -- safe to launch.")
