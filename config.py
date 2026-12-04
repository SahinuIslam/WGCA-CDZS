
import os
import numpy as np

# ===========================================================================
# PATHS
# ===========================================================================
# Local layout (relative to this folder by default):
#   Data/                     the data folder (Chikusei/, IndianPines/, Salinas/,
#                             ..., wavelengths/), same layout as before
#   HyperSL_weights/10_base_mask95_checkpoint.pt
# run.py --data-root / --hypersl-ckpt (environment variables WGCA_DATA_ROOT /
# WGCA_HYPERSL_CKPT) point them elsewhere.
REPO_ROOT    = os.path.dirname(os.path.abspath(__file__))
DRIVE        = REPO_ROOT
DATA_ROOT    = os.environ.get('WGCA_DATA_ROOT') or f'{REPO_ROOT}/Data'
WAVE_ROOT    = f'{DATA_ROOT}/wavelengths'
HYPERSL_CKPT = (os.environ.get('WGCA_HYPERSL_CKPT')
                or f'{REPO_ROOT}/HyperSL_weights/10_base_mask95_checkpoint.pt')

# Built once by prepare_chikusei.py. ~2.9 GB, ~30-60 min. Do NOT rebuild per run.
CHIKUSEI_IMDB = f'{DATA_ROOT}/Chikusei/Chikusei_imdb_128.pickle'

CKPT_ROOT   = f'{REPO_ROOT}/ckpt_GCC'
LOG_ROOT    = f'{REPO_ROOT}/logs'
RESULT_ROOT = f'{REPO_ROOT}/results'

# ===========================================================================
# EXPERIMENT
# ===========================================================================
TARGET     = os.environ.get('WGCA_TARGET') or 'SA'   # IP | SA | KSC | HanChuan | HongHu | LongKou | Houston
                                                   # (run.py --target sets WGCA_TARGET)
N_SEEDS    = 1        # seeds run per session. KEEP AT 1 -- see SEED_INDEX.

# ===========================================================================
# WHICH SEED THIS SESSION RUNS  <-- THE ONLY LINE YOU CHANGE PER SEED
# ===========================================================================
# Both runners iterate `for iDataSet in range(N_SEEDS)`, and every array,
# checkpoint name and cache key is indexed by iDataSet. Rather than rewrite
# that indexing, the runners take a ONE-ELEMENT seed list, SEEDS[SEED_INDEX],
# so iDataSet is always 0 and the aggregation at the end averages exactly the
# one seed that ran (no zero rows dragging the mean down).
#
# checkpoints_path() appends /seed<SEED_INDEX>, so each seed gets its own
# directory for weights, _state, best_*.mat AND the adj_/aug_imdb_ caches.
# Seeds therefore cannot overwrite each other, and each seed keeps its own
# fixed cache -- which is what makes runs within a seed comparable.
#
# The IR/R split is re-derived from SEEDS[SEED_INDEX] at the top of each
# runner and then passed through split_rules.build_valid_split(), so it is
# reproducible from the seed alone -- nothing about the split is stored.
#
#   SEED_INDEX = 0  -> SEEDS[0] = 1233
#   SEED_INDEX = 1  -> SEEDS[1] = 1226   ... through SEED_INDEX = 9 -> 1320
#   (run.py --seed-index sets WGCA_SEED_INDEX)
SEED_INDEX = int(os.environ.get('WGCA_SEED_INDEX') or 0)
EPISODES   = 10000    
TEST_EVERY = 100       # test() + maybe-checkpoint + resume-state write
LOG_EVERY  = 20

# [1324, 1223, 1235, 12, 1330, 1, 4, 5, 1081, 1229, 2370, 2985]
SEEDS = [1233, 1226, 152, 6, 1229, 7, 3201, 14931, 1223, 1320]

assert 0 <= SEED_INDEX < len(SEEDS), f'SEED_INDEX={SEED_INDEX} outside 0..{len(SEEDS)-1}'


CHUNK_SIZE = 1024

NUM_PER_CLASS     = 20     # episode size. HOLD FIXED across baseline and ours,


CODEBASE = 'WGCA-CDZS'

ADV_MODE = 'cond_entropy'
assert ADV_MODE == 'cond_entropy', 'this codebase has only the cond_entropy arm'
F_DI_DISCRIMINATORS = ('D_R', 'D_IR')                # the f_di adversary
ADV_DISCRIMINATORS  = ('D_D',) + F_DI_DISCRIMINATORS  # never loaded by Stage 2


def adv_tag():
    """Seed-directory suffix for the adversary arm (same as the earlier builds)."""
    return '_condent'



assert EPISODES % TEST_EVERY == 0, (EPISODES, TEST_EVERY)


CKPT_METRIC = 'IR_acc'


RNG_FIX = 'all'
assert RNG_FIX in ('none', 'p1', 'p23', 'all')


KMEANS_WARM_START = True


ABLATION_TABLE = True

LAMBDA1 = 0.1     # on L_G   (GraphSAGE unsupervised loss)
LAMBDA2 = 0.5      # on L_reg (entropy + anti-collapse)
                           # or the comparison is not controlled.

ZS_ASSIGN = 'hungarian'


FUSION = 'att'
FUSION_DETACH_DS = True   # stop-gradient on f_ds inside FiLM (protects L3)
FILM_BOUND = 0.5          # only used by 'film_tanh'


S2_L2_NORM = True

SEQ_BACKBONE = 'transformer'
assert SEQ_BACKBONE == 'transformer', 'this codebase has only the Transformer backbone'

# ---- v3: number of stages and what one SpeAttn token is -----------------
ATTN_STAGES  = 3          # THIS ZIP: 3 BothAttn stages applied one after the
                          # other, as in v2 (the attn1g8 zip: 1). Stage 1 of the
                          # three starts from the same weights as attn1g8's one
                          # stage (same seed), so 3g8 vs 1g8 differs in the two
                          # extra stages only.
SPE_TOKENS   = 'group'    # THIS ZIP: 'group', v2's 8 x 16 tokens (as attn1g8).
                          # 'feature': each of the 128 features is one token, so
                          #            SpeAttn attends over 128 tokens per pixel (v3)
                          # 'group'  : SPE_GROUP_TOKENS tokens of 128/SPE_GROUP_TOKENS
                          #            features each 
SPE_LIFT_DIM = 16         # 'feature' only: each one-number token is lifted to this
                          # width by a shared Linear(1, 16) (LayerNorm over one
                          # number is always 0) and mapped back after the mixer.
                          # 16 with 4 heads keeps v2's spectral head width (4).
                          # If preflight stage 8b runs out of memory, 8 halves
                          # the spectral activations (4 heads of 2); the seed
                          # folder and dataset names change with it.
SPE_GROUP_TOKENS = 8      # 'group' only: number of channel groups (v2: 8)
assert ATTN_STAGES >= 1, ATTN_STAGES
assert SPE_TOKENS in ('feature', 'group'), SPE_TOKENS

ATTN_HEADS   = 4      # spatial: 128/4 = 32 per head; spectral: 16/4 = 4 per head
                      # (16 = SPE_LIFT_DIM for 'feature', 128/8 for 'group')
ATTN_FF_MULT = 2      # FFN width = 2 x d_model
ATTN_POS_EMB = True   # fixed sin/cos code (no parameters). Attention sees the
                      # tokens as an unordered set without it. For 'feature'
                      # tokens it is the only thing that tells feature i from j.


V2_BRIDGE = dict(stages=3, spe_tokens='group', spe_group_tokens=8)


def bridge_arch():
    """The sequence-stage settings that decide the bridge's weights. Written
    into every _state_<i>.json; Stage 1 resume, the "done" skip, Stage 2 and
    notebook Cell 4 refuse a state written with different values."""
    a = dict(stages=int(ATTN_STAGES), spe_tokens=SPE_TOKENS,
             heads=int(ATTN_HEADS), ff_mult=int(ATTN_FF_MULT), pos=bool(ATTN_POS_EMB))
    if SPE_TOKENS == 'feature':
        a['spe_lift_dim'] = int(SPE_LIFT_DIM)
    else:
        a['spe_group_tokens'] = int(SPE_GROUP_TOKENS)
    return a


def state_bridge_arch(st):
    """Bridge settings recorded in a _state_<i>.json payload. Files written
    before v3 have none and were all produced by the v2 bridge."""
    return st.get('bridge_arch') or dict(V2_BRIDGE)


def check_bridge_arch(st, want=None):
    """Raise if a state file was written by a different bridge. Compared on
    the keys the state records (a legacy state records only V2_BRIDGE's)."""
    want = bridge_arch() if want is None else want
    got = state_bridge_arch(st)
    diff = {k: (got[k], want.get(k)) for k in got if got[k] != want.get(k)}
    if diff:
        raise RuntimeError(
            f'checkpoint state was written by a different bridge: '
            + ', '.join(f'{k} state={g!r} config={w!r}' for k, (g, w) in diff.items())
            + '. Its weights do not fit this model (or would train a different '
              'experiment). Use the checkpoint folder for this arm (run.py --ckpt), '
              'or none to train it from scratch.')


def seed_tag():
    """Name suffix for this seed: '_s<value>', e.g. '_s1081'. Appended to the
    seed folder (checkpoints_path) and to runlog.run_label(), so run records,
    Stage 1 log files and result .npy names carry it too."""
    return f'_s{int(SEEDS[SEED_INDEX])}'


def seed_record():
    """Which seed this run is. Written into every _state_<i>.json."""
    return dict(seed_index=int(SEED_INDEX), seed=int(SEEDS[SEED_INDEX]))


def state_seed(st):

    return {k: st.get(k) for k in ('seed_index', 'seed')}


def check_seed(st):
    """Raise unless a state file was written for exactly this seed (index and
    value). A checkpoint from another seed has the same folder layout and
    loads without any error -- but it was trained on another split."""
    got, want = state_seed(st), seed_record()
    if got == want:
        return
    if got['seed'] is None:
        why = ('it records no seed, so it was written by an earlier build that '
               'named seeds by index only')
    else:
        why = f"it was trained on seed {got['seed']} (index {got['seed_index']})"
    raise RuntimeError(
        f'checkpoint state does not belong to this run: {why}. This run is '
        f"SEED_INDEX={SEED_INDEX} -> seed {want['seed']}. Its split and weights are "
        f'a different experiment. Use the checkpoint folder for this seed (run.py '
        f'--ckpt), or none to train from scratch.')


def check_no_gate(st):
    """Raise if a state file was written with a checkpoint gate (its 'ckpt'
    block records min_episode > 1, e.g. 1000 in every earlier build). Its
    best checkpoint was chosen from fewer evaluations, so it is a different
    selection rule; resuming it here would mix the two."""
    g = (st.get('ckpt') or {}).get('min_episode')
    if g not in (None, 0, 1):
        raise RuntimeError(
            f'checkpoint state was written with a checkpoint gate at episode {g}; '
            f'this codebase has no gate (every evaluation can be selected). '
            f'Remove this checkpoint folder (train from scratch) or use the '
            f'codebase that wrote it.')


def _arch_suffix():
    """'<stages>g<groups>' or '<stages>f<lift>', e.g. '3g8' (this zip), '1g8',
    '1f16'. Every layout is named, the 3-stage grouped one included.

    Earlier v3 zips returned '' for 3 stages x 8 groups, so that layout reused
    v2's names ('_attn', 'transformer'). Not here: v2's run records carry the
    seed value too, and v2's list and this one share seed 1233 at index 0, so
    a v2 (gated) record and a run of this zip would get the same
    compare_backbones key (target, index, seed, adv, label) and be merged into
    one run. v2's own runs keep their names; v2 states cannot resume here
    anyway (check_seed, check_no_gate)."""
    tok = f'f{SPE_LIFT_DIM}' if SPE_TOKENS == 'feature' else f'g{SPE_GROUP_TOKENS}'
    return f'{ATTN_STAGES}{tok}'


def backbone_tag():
    """Seed-directory suffix for the backbone: '_attn3g8' for this zip's default
    (3 stages, 8 group tokens), '_attn1g8' for the attn1g8 zip (1 stage),
    '_attn1f16' for the per-feature v3 zip; v2 itself used '_attn'."""
    return '_attn' + _arch_suffix() + ('' if ATTN_POS_EMB else '-nopos')


def backbone_label():
    """Backbone name in run records, log names and the notebook's ARM_TAG:
    'transformer3g8' for this zip's default, 'transformer1g8' for the attn1g8
    zip, 'transformer1f16' for the per-feature v3 zip; v2 itself wrote
    'transformer'."""
    return 'transformer' + _arch_suffix() + ('' if ATTN_POS_EMB else '-nopos')


def bridge_desc():
    """Human-readable stage layout for the [cfg] line and logs."""
    spe = (f'SpeAttn 128 feature tokens (lift 1->{SPE_LIFT_DIM})' if SPE_TOKENS == 'feature'
           else f'SpeAttn {SPE_GROUP_TOKENS} group tokens x {128 // SPE_GROUP_TOKENS}')
    return f'{ATTN_STAGES} x BothAttn, {spe}'



RUNLOG_DIR = f'{REPO_ROOT}/runlogs'
RUN_BENCH  = True   # bridge-only speed test at the end of each stage (~10 s,
                    # forked RNG, after results are final; changes nothing)


SAGE_Q       = 10
SAGE_NUM_NEG = 100

S2_FINAL_KMEANS = 'last_batch'     # 'last_batch' | 'all_nodes'
assert S2_FINAL_KMEANS in ('all_nodes', 'last_batch')

# ===========================================================================
# SOFT CLUSTER ASSIGNMENT (genlogits -> L_reg)
# ===========================================================================
# Distances to the K-Means centroids are divided by each row's own standard
# deviation across centroids, then log-softmaxed. Row-adaptive because the
# embedding scale grows during fine-tuning (q_pro_w absmax 0.157 -> 0.343 over
# the first 8 iterations), so any FIXED temperature drifts out of calibration.
# tau multiplies that row scale: smaller = sharper.
#   tau 1.00 -> entropy ~1.02   (measured on IP, R_task=6: uniform is log(6) = 1.79;
#                                 for KSC, R_task=5, uniform is log(5) = 1.61)
#   tau 0.25 -> entropy ~0.00   (effectively hard assignment)
SOFT_ASSIGN_TAU = 1.0

# L_reg = ent_loss + ne_loss, split so the two can be weighted separately.
# ent_loss rewards CONFIDENT per-sample predictions -> a collapse pressure.
# ne_loss penalises a peaked MEAN prediction        -> the anti-collapse term.

LAMBDA2_ENT = 0.5
LAMBDA2_NE  = 0.5

# ===========================================================================
# DATASETS
# ===========================================================================
# `data_key` : the actual variable name inside the .mat. NOT derivable from the
#              filename for every dataset -- KSC stores its cube under 'data',
#              which is why self_utils.load_data2 needs it passed explicitly.
# `axis`     : 'hwc' if the cube is (H, W, C); 'chw' if (C, H, W). KSC is the
#              odd one out and is transposed on load -- inside load_data2,
#              BEFORE the per-band standardisation (see self_utils.load_data2).
# `wave`     : REAL per-band centre wavelengths (nm), one .npy per sensor,
#              recovered from the calibration files listed under WAVELENGTHS.
#              There is no synthetic fallback anywhere in the codebase: a
#              missing or malformed file stops the run.
# `wave_range`: (min, max) band centre in nm of that real file, to
#              0.01 nm. wavelengths() checks the loaded array against it
#              (0.5 nm tolerance), so a linear/placeholder grid cannot be
#              dropped in under the right filename and pass silently.
# `ir/r`     : seen / zero-shot class split. WHU-Hi splits marked NEW are
#              defined for this work -- no published CDZS split exists.
DATASETS = {
    'IP': dict(
        dir='IndianPines',
        data='indian_pines_corrected.mat', data_key='indian_pines_corrected',
        label='indian_pines_gt.mat',       label_key='indian_pines_gt',
        wave='IndianPines_wavelengths.npy', wave_range=(400.02, 2489.11),
        axis='hwc', shape=(145, 145, 200),
        classes=16, ir_task=10, r_task=6, channels=200,
        sensor='AVIRIS', split_source=''),

    'SA': dict(
        dir='Salinas',
        data='salinas_corrected.mat', data_key='salinas_corrected',
        label='salinas_gt.mat',       label_key='salinas_gt',
        wave='Salinas_wavelengths.npy', wave_range=(365.93, 2486.62),
        axis='hwc', shape=(512, 217, 204),
        classes=16, ir_task=10, r_task=6, channels=204,
        sensor='AVIRIS', split_source=''),

    'KSC': dict(
        dir='KSC',
        data='KSC_data.mat', data_key='data',     # NOT 'KSC_data'
        label='KSC_gt.mat',  label_key='gt',      # NOT 'KSC_gt'
        wave='KSC_wavelengths.npy', wave_range=(408.56, 2438.0),
        axis='chw', shape=(176, 512, 614),        # band-first; transposed on load
        classes=13, ir_task=8, r_task=5, channels=176,
        sensor='AVIRIS', split_source=''),

    'HanChuan': dict(
        dir='WHU-Hi-HanChuan',
        data='WHU_Hi_HanChuan.mat',     data_key='WHU_Hi_HanChuan',
        label='WHU_Hi_HanChuan_gt.mat', label_key='WHU_Hi_HanChuan_gt',
        wave='HanChuan_wavelengths.npy', wave_range=(398.57, 1001.92),
        axis='hwc', shape=(1217, 303, 274),
        classes=16, ir_task=10, r_task=6, channels=274,
        sensor='Nano-Hyperspec', split_source=''),

    'HongHu': dict(
        dir='WHU-Hi-HongHu',
        data='WHU_Hi_HongHu.mat',     data_key='WHU_Hi_HongHu',
        label='WHU_Hi_HongHu_gt.mat', label_key='WHU_Hi_HongHu_gt',
        wave='HongHu_wavelengths.npy', wave_range=(401.81, 999.28),
        axis='hwc', shape=(940, 475, 270),
        classes=22, ir_task=14, r_task=8, channels=270,
        sensor='Nano-Hyperspec', split_source=''),

    'LongKou': dict(
        dir='WHU-Hi-LongKou',
        # This file holds BOTH the cube and the ground truth ('data' and 'gt'),
        # unlike every other dataset which ships them separately. A stray
        # WHU_Hi_LongKou_gt.mat also exists; pointing label_path at the same
        # file and naming the key explicitly avoids depending on which one is
        # correct.
        data='WHU_Hi_LongKou_data.mat', data_key='data',
        label='WHU_Hi_LongKou_data.mat', label_key='gt',
        wave='LongKou_wavelengths.npy', wave_range=(401.81, 999.28),
        axis='hwc', shape=(550, 400, 270),
        classes=9, ir_task=5, r_task=4, channels=270,
        sensor='Nano-Hyperspec', split_source=''),

    'Houston': dict(
        dir='Houston',
        # scipy.io.whosmat: Houston (349,1905,144) uint16 | Houston_GT
        # (349,1905) double. Not v7.3/HDF5, so sio.loadmat reads both. The GT
        # is double, not uint8; the runners cast labels with .astype(np.int64).
        data='Houston.mat',     data_key='Houston',
        label='Houston_GT.mat', label_key='Houston_GT',
        wave='Houston13_wavelengths.npy', wave_range=(380.00, 1045.38),
        axis='hwc', shape=(349, 1905, 144),

        classes=15, ir_task=10, r_task=5, channels=144,
        sensor='CASI-1500', split_source=''),
}

SPLIT_RULES = {}


CHIKUSEI = dict(
    dir='Chikusei',
    data='HyperspecVNIR_Chikusei_20140729.mat',               data_key='chikusei',
    label='HyperspecVNIR_Chikusei_20140729_Ground_Truth.mat', label_key='GT',
    wave='Chikusei_wavelengths.npy', wave_range=(362.59, 1018.02),
    shape=(2517, 2335, 128), classes=19, channels=128,
    sensor='Headwall Hyperspec VNIR-C')


def dataset(target=None):
    t = target or TARGET
    if t not in DATASETS:
        raise KeyError(f"Unknown target '{t}'. Known: {list(DATASETS)}")
    d = dict(DATASETS[t])
    d['data_path']  = f"{DATA_ROOT}/{d['dir']}/{d['data']}"
    d['label_path'] = f"{DATA_ROOT}/{d['dir']}/{d['label']}"
    d['wave_path']  = f"{WAVE_ROOT}/{d['wave']}"
    return d


def chikusei():
    d = dict(CHIKUSEI)
    d['data_path']  = f"{DATA_ROOT}/{d['dir']}/{d['data']}"
    d['label_path'] = f"{DATA_ROOT}/{d['dir']}/{d['label']}"
    d['wave_path']  = f"{WAVE_ROOT}/{d['wave']}"
    return d


# ===========================================================================
# WAVELENGTHS (nm, per-band centres) -- all from sensor calibration files
# ===========================================================================
# Chikusei    : ENVI .hdr distributed with the dataset (um -> nm)
# IndianPines : JPL 1992 AVIRIS calibration (Purdue MultiSpec), bands
#               [104-108],[150-163],[220] of the 220-channel table removed
# Salinas     : AVIRIS scene .hdr, bands [108-112],[154-167],[224] removed
# KSC         : KSC flight (March 1996) calibration -- a DIFFERENT AVIRIS
#               acquisition from Salinas, hence a different starting wavelength
# WHU-Hi x3   : ENVI .hdr distributed with the dataset
# Houston     : Houston13_wavelengths.npy, 144 bands, 380.00-1045.38 nm. That
#               range was read off the .npy itself, so the range check guards
#               against a swapped file, not against a placeholder grid;
#               preflight stage 4 warns if the grid is exactly uniform.
#
# These files are the ONLY wavelength source. There is no linear/placeholder
# grid anywhere in the codebase any more (hypersl_bridge used to ship
# one and ZSDAModel booted on it); a missing, mis-sized or out-of-range file
# raises here instead of degrading to synthetic values.
_wave_cache = {}
_WAVE_RANGE_TOL_NM = 0.5


def _validate_wavelengths(w, meta, name, path):
    n = meta['channels']
    if w.ndim != 1:
        raise ValueError(f"{name}: {path} has shape {w.shape}, expected ({n},)")
    if w.size != n:
        raise ValueError(f"{name}: {w.size} wavelengths in {path}, "
                         f"but {n} bands in config")
    if not np.all(np.isfinite(w)):
        raise ValueError(f"{name}: non-finite wavelength values in {path}")
    if w.max() < 25.0:
        raise ValueError(f"{name}: max {w.max():.4f} -- this file is in "
                         f"micrometres, not nm. Convert it once (x1000); "
                         f"nothing here converts units silently.")
    lo, hi = meta['wave_range']
    if abs(w.min() - lo) > _WAVE_RANGE_TOL_NM or abs(w.max() - hi) > _WAVE_RANGE_TOL_NM:
        raise ValueError(
            f"{name}: {path} spans {w.min():.2f}-{w.max():.2f} nm, but the real "
            f"calibration spans {lo:.2f}-{hi:.2f} nm. This is not the "
            f"calibrated band-centre file (a linear placeholder grid would "
            f"land here). Replace the .npy; do not edit wave_range to match it.")


def wavelengths(name):
    """name: 'chikusei' or a target key. Real calibrated centres (nm), (C,)
    float64, validated on first read and cached."""
    if name not in _wave_cache:
        meta = chikusei() if name == 'chikusei' else dataset(name)
        path = meta['wave_path']
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{name}: real wavelength file not found: {path}. There is no "
                f"fallback -- put the calibrated .npy in WAVE_ROOT.")
        w = np.load(path).astype(np.float64)
        _validate_wavelengths(w, meta, name, path)
        _wave_cache[name] = w
    return _wave_cache[name]


def source_wavelengths():
    return wavelengths('chikusei')


def target_wavelengths(target=None):
    return wavelengths(target or TARGET)


def checkpoints_path(target=None, seed_index=None):
    """Per-seed directory. Weights, _state_0.json, best_0.mat and the
    adj_0/aug_imdb_0 caches all live here, so seeds are fully isolated.
    This zip: seed<i>_attn3g8_condent_s<value>, e.g. seed0_attn3g8_condent_s1233
    (3 stages, 8 group tokens, cond_entropy, the seed value). The attn1g8 zip
    uses seed<i>_attn1g8_condent_s<value>; v2 itself (same bridge as this zip,
    gated, no seed value in the name) used seed<i>_attn_condent. (A second,
    identical copy of this function that used to follow summary() was removed.)"""
    si = SEED_INDEX if seed_index is None else seed_index
    p = f'{CKPT_ROOT}/{target or TARGET}/seed{si}{backbone_tag()}{adv_tag()}{seed_tag()}'
    os.makedirs(p, exist_ok=True)
    return p


def summary():
    d = dataset()
    return (f"source=Chikusei -> target={TARGET} ({d['sensor']}) "
            f"classes={d['classes']} (IR {d['ir_task']} / R {d['r_task']}) "
            f"bands={d['channels']} | "
            f"SEED_INDEX={SEED_INDEX} (seed={SEEDS[SEED_INDEX]}) "
            f"episodes={EPISODES} | "
            f"chunk={CHUNK_SIZE} num_per_class={NUM_PER_CLASS} | "
            f"split: unconstrained random draw from the seed | "
            f"ckpt: no gate, patience off (full {EPISODES} ep), "
            f"best on {CKPT_METRIC} | "
            f"stage2: lambda1={LAMBDA1} lambda2={LAMBDA2} (ent={LAMBDA2_ENT} ne={LAMBDA2_NE}) Q={SAGE_Q} num_neg={SAGE_NUM_NEG} "
            f"decode={S2_FINAL_KMEANS} | adj=conn8_sym rng_fix={RNG_FIX} "
            f"km_init={'warm' if KMEANS_WARM_START else 'fresh'} ablation={ABLATION_TABLE} fusion={FUSION} s2_l2norm={S2_L2_NORM} | "
            f"adv={ADV_MODE} D_fdi={'/'.join(F_DI_DISCRIMINATORS)} | "
            f"backbone={SEQ_BACKBONE} [{bridge_desc()}]"
            f" (heads={ATTN_HEADS} ff={ATTN_FF_MULT}x pos={'sincos' if ATTN_POS_EMB else 'none'})")
