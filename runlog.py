
import datetime
import hashlib
import json
import os
import time

import numpy as np
import torch

import config as CFG

SCHEMA = 1


# ---------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def backbone_label():
    """The backbone name in records: 'transformer1g8' (this zip), 'transformer1f16'
    (per-feature v3 zip), or
    'transformer' for the v2 bridge; '-nopos' without the position code.
    Defined in config so the notebook builds the same names."""
    return CFG.backbone_label()


def adv_mode():
    """The f_di adversary arm (always cond_entropy in this codebase)."""
    return CFG.ADV_MODE


def run_label():
    """Backbone label, adversary suffix and seed value --
    'transformer1g8_condent_s1081'. Used in every file name; the seed value
    keeps runs of different seeds under the same index apart."""
    return backbone_label() + CFG.adv_tag() + CFG.seed_tag()


def gpu_name():
    try:
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    except Exception:
        return 'unknown'


def meta(ir_classes=None, r_classes=None):
    m = dict(target=CFG.TARGET, seed_index=int(CFG.SEED_INDEX),
             seed=int(CFG.SEEDS[CFG.SEED_INDEX]),
             backbone=CFG.SEQ_BACKBONE, label=backbone_label(),
             adv_mode=adv_mode(), run_label=run_label(),
             attn=dict(heads=CFG.ATTN_HEADS, ff_mult=CFG.ATTN_FF_MULT,
                       pos='sincos' if CFG.ATTN_POS_EMB else 'none',
                       stages=CFG.ATTN_STAGES, spe_tokens=CFG.SPE_TOKENS,
                       **({'spe_lift_dim': CFG.SPE_LIFT_DIM} if CFG.SPE_TOKENS == 'feature'
                          else {'spe_group_tokens': CFG.SPE_GROUP_TOKENS})),
             codebase=CFG.CODEBASE,
             summary=CFG.summary(), gpu=gpu_name(), torch=torch.__version__)
    if ir_classes is not None:
        m['split'] = dict(IR=sorted(int(c) for c in ir_classes),
                          R=sorted(int(c) for c in r_classes))
    return m


def stage2_arm():
    """Stage 2 settings that change its result. Records keep one entry per arm,
    so replaying Stage 2 under another arm never overwrites the first."""
    return (f"rng-{CFG.RNG_FIX}_km-{'warm' if CFG.KMEANS_WARM_START else 'fresh'}"
            f"_l1-{CFG.LAMBDA1}_ent-{CFG.LAMBDA2_ENT}_ne-{CFG.LAMBDA2_NE}"
            f"_tau-{CFG.SOFT_ASSIGN_TAU}_dec-{CFG.S2_FINAL_KMEANS}"
            f"_fus-{CFG.FUSION}_l2-{int(CFG.S2_L2_NORM)}")


# ---------------------------------------------------------------------------
# record I/O
# ---------------------------------------------------------------------------
def _path(seed_dir):
    return os.path.join(seed_dir, 'run_record.json')


def load(seed_dir):
    """Existing record for this seed dir, or a fresh one. Refuses a record that
    belongs to a different target / seed / backbone / adversary -- mixing two
    runs in one record is exactly what the separate seed folders exist to
    prevent. A record without adv_mode predates the switch and is cond_warmup. The
    seed VALUE is compared too, not only the index."""
    p = _path(seed_dir)
    rec = {'schema': SCHEMA}
    if os.path.exists(p):
        with open(p) as f:
            rec = json.load(f)
    m = rec.get('meta')
    if m:
        want = (CFG.TARGET, int(CFG.SEED_INDEX), int(CFG.SEEDS[CFG.SEED_INDEX]),
                backbone_label(), adv_mode())
        have = (m.get('target'), m.get('seed_index'), m.get('seed'),
                m.get('label'), m.get('adv_mode', 'cond_warmup'))
        if have != want:
            raise RuntimeError(f'{p} belongs to run {have}, this session is {want}. '
                               f'Wrong checkpoint dataset in this seed directory?')
    return rec


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if torch.is_tensor(o):
        return o.detach().cpu().tolist()
    raise TypeError(f'not JSON serialisable: {type(o)}')


def _atomic_write(path, obj):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path + '.tmp', 'w') as f:
        json.dump(obj, f, indent=1, default=_jsonable)
    os.replace(path + '.tmp', path)


def save(seed_dir, rec):
    """Write the record into the seed dir and a uniquely named copy into
    RUNLOG_DIR. Returns the copy's path."""
    rec['schema'] = SCHEMA
    rec['updated'] = now()
    _atomic_write(_path(seed_dir), rec)
    out = os.path.join(CFG.RUNLOG_DIR, f'runlog_{CFG.TARGET.lower()}_seed'
                                       f'{CFG.SEED_INDEX}_{run_label()}.json')
    _atomic_write(out, rec)
    return out


# ---------------------------------------------------------------------------
# what goes in
# ---------------------------------------------------------------------------
def params(model):
    b = model.netbridge
    trainable = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
    return dict(seq_stages=sum(p.numel() for p in b..parameters()),
                bridge_trainable=trainable(b),
                all_trainable=sum(trainable(getattr(model, 'net' + n))
                                  for n in model.model_names))


def aug_hash(aug_imdb):
    """md5 over the three R-pixel views, labels and coordinates. Two arms of the
    same seed must show the same value, or their Stage 2 inputs differ."""
    h = hashlib.md5()
    for k in ('data_0', 'data_1', 'data_2', 'label', 'Row', 'Clo'):
        h.update(np.ascontiguousarray(aug_imdb[k]).tobytes())
    return h.hexdigest()


def stage1_from_state(seed_dir, i=0, backfill=True):
    """Stage 1 summary from _state_<i>.json, the file every Stage 1 writes.
    Used at the end of Stage 1, and by Stage 2 to backfill a record for a seed
    trained before run records existed (no timing for those)."""
    p = os.path.join(seed_dir, f'_state_{i}.json')
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        st = json.load(f)
    c, a = st.get('ckpt') or {}, st.get('artifact') or {}
    eh = st.get('eval_history') or []
    out = dict(done=st.get('done'), stop_reason=st.get('stop_reason'),
               episodes_run=int(st.get('episode', -1)) + 1,
               ckpt_metric=st.get('metric'),
               best_episode=a.get('episode'), best_score=c.get('best_score'),
               n_evals=c.get('n_offers'),
               best=dict(R=a.get('R_acc'), R_di=a.get('R_di_acc'),
                         IR=a.get('IR_acc'), IR_di=a.get('IR_di_acc')),
               last=(dict(episode=int(eh[-1][0]), R=eh[-1][1], IR=eh[-1][3])
                     if eh else None),
               eval_history=eh)       # rows: [episode, R, R_di, IR, IR_di]
    if backfill:
        out['backfilled_from'] = os.path.basename(p)
    return out


# ---------------------------------------------------------------------------
# bridge-only speed test
# ---------------------------------------------------------------------------
def bench_bridge(bridge, batch, reps=30, warmup=5, patch=9):
    """
    Times proj + the sequence stage(s) alone on a fixed random batch of
    (batch, patch, patch, hypersl_dim) embeddings -- the exact input the
    training loop feeds them. Same batch, same procedure for both backbones,
    so the numbers are directly comparable on the same GPU.

      fwd_ms      eval mode, no grad (inference cost)
      fwd_bwd_ms  train mode, forward + backward (training cost)
      peak_mb     GPU memory above the pre-benchmark level during fwd+bwd
                  (the activations the stages keep for backward)

    Runs on a forked RNG and clears the gradients it creates: call it only
    after the stage's results are final, and nothing downstream can tell it ran.
    """
    dev = next(bridge.parameters()).device
    cuda = dev.type == 'cuda'
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    out = dict(gpu=gpu_name(), batch=int(batch), reps=reps, when=now())
    was_training = bridge.training
    with torch.random.fork_rng(devices=[dev.index or 0] if cuda else []):
        x = torch.randn(batch, patch, patch, bridge.hypersl_dim, device=dev)
        try:
            bridge.eval()
            with torch.no_grad():
                for _ in range(warmup):
                    bridge.forward_from_embeddings(x)
                sync(); t = time.perf_counter()
                for _ in range(reps):
                    bridge.forward_from_embeddings(x)
                sync(); out['fwd_ms'] = (time.perf_counter() - t) / reps * 1e3

            bridge.train()
            if cuda:
                torch.cuda.reset_peak_memory_stats(dev)
                base = torch.cuda.memory_allocated(dev)
            for _ in range(warmup):
                bridge.forward_from_embeddings(x).square().mean().backward()
            sync(); t = time.perf_counter()
            for _ in range(reps):
                bridge.forward_from_embeddings(x).square().mean().backward()
            sync(); out['fwd_bwd_ms'] = (time.perf_counter() - t) / reps * 1e3
            if cuda:
                out['peak_mb'] = (torch.cuda.max_memory_allocated(dev) - base) / 2 ** 20
        finally:
            bridge.zero_grad(set_to_none=True)
            bridge.train(was_training)
    return out


def bench_line(b):
    pk = f" | peak +{b['peak_mb']:.0f} MB" if 'peak_mb' in b else ''
    return (f"[bench] {run_label()} bridge, batch {b['batch']} on {b['gpu']}: "
            f"fwd {b['fwd_ms']:.2f} ms | fwd+bwd {b['fwd_bwd_ms']:.2f} ms{pk}")
