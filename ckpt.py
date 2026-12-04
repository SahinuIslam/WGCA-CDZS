

import json
import os
import shutil

import torch
import torch.nn as nn


# Networks Stage 2 actually loads (load_networks skips the discriminators).
AVG_NAMES = ['bridge', 'G_D', 'G_T', 'FS', 'C_R', 'C_IR', 'projector']

# Saved too, so a Stage 1 resume can restore a complete model. Stage 2 skips
# them by design. Same layout as cond_warmup (cond_entropy uses D_R + D_IR);
# model_names() below reads the list off the model.
COPY_NAMES = ['D_D', 'D_R', 'D_IR']

ALL_NAMES = AVG_NAMES + COPY_NAMES


def model_names(model):
    """Every network this model owns, in AVG_NAMES-first order: the seven
    Stage 2 loads, then D_D, D_R and D_IR."""
    rest = [n for n in model.model_names if n not in AVG_NAMES]
    assert set(AVG_NAMES) <= set(model.model_names), model.model_names
    return AVG_NAMES + rest


# ---------------------------------------------------------------------------
# state_dict I/O
# ---------------------------------------------------------------------------
def _net(model, name):
    return getattr(model, 'net' + name)


def _strip_encoder(sd):
    """Drop the frozen HyperSL encoder from a bridge state_dict."""
    return {k: v for k, v in sd.items() if not k.startswith('encoder.')}


def save_nets(model, out_dir, names=None, strip_encoder=True):
    """Write each network's state_dict to out_dir/<name>.pth on CPU."""
    os.makedirs(out_dir, exist_ok=True)
    for name in (model_names(model) if names is None else names):
        sd = {k: v.detach().cpu().clone()
              for k, v in _net(model, name).state_dict().items()}
        if strip_encoder and name == 'bridge':
            sd = _strip_encoder(sd)
        torch.save(sd, os.path.join(out_dir, f'{name}.pth'))


def load_nets(model, in_dir, names=None, strict=True, verbose=True):
    """
    Restore networks written by save_nets().

    Used for the STAGE 1 RESUME path, deliberately in place of
    model.load_networks(): that method skips D_D/D_R/D_IR by design, because
    Stage 2 does not use them. For a resume that is wrong -- it reloads the
    generator and leaves the three discriminators at random initialisation, so
    every reconnect restarts the adversarial game against a fresh opponent
    while the generator carries on. Here every network the model owns is
    restored (all ten).
    """
    names = model_names(model) if names is None else names
    loaded = []
    for name in names:
        p = os.path.join(in_dir, f'{name}.pth')
        if not os.path.exists(p):
            if strict:
                raise FileNotFoundError(f'resume checkpoint missing: {p}')
            continue
        net = _net(model, name)
        sd = torch.load(p, map_location='cpu')
        if name == 'bridge':
            # encoder.* was stripped on save; it is already correct in the live
            # model from load_hypersl_checkpoint(). Assert that the ONLY things
            # missing are encoder keys, so a genuinely truncated file still fails.
            missing, unexpected = net.load_state_dict(sd, strict=False)
            non_enc = [k for k in missing if not k.startswith('encoder.')]
            if non_enc or unexpected:
                raise RuntimeError(
                    f'bridge checkpoint mismatch at {p}: '
                    f'missing(non-encoder)={non_enc[:5]} unexpected={unexpected[:5]}')
        else:
            net.load_state_dict(sd, strict=True)
        loaded.append(name)
    if verbose:
        print(f'[ckpt] restored {len(loaded)}/{len(names)} networks from {in_dir}')
    return loaded


# ---------------------------------------------------------------------------
# which f_di adversary produced a state file
# ---------------------------------------------------------------------------
def state_adv_mode(st):
    """ADV_MODE recorded in a _state_<i>.json payload. Files written before
    the switch existed carry no key and were all produced by the cond_warmup protocol."""
    return st.get('adv_mode') or (st.get('ckpt') or {}).get('adv_mode') or 'cond_warmup'


def check_adv_mode(st, adv_mode):
    """Raise if a state file came from a different ADV_MODE arm. This codebase
    only trains cond_entropy, but a cond_warmup checkpoint has the same
    network shapes, so without this a cond_warmup seed would resume -- or be evaluated
    by Stage 2 -- as cond_entropy without any error."""
    got = state_adv_mode(st)
    if got != adv_mode:
        raise RuntimeError(
            f'checkpoint state was written under ADV_MODE={got!r}, config says '
            f'{adv_mode!r}. These are different ablation arms. Use the '
            f'checkpoint folder for {adv_mode!r} (or none, to train it from '
            f'scratch); {got!r} runs need the codebase that has that arm.')


# ---------------------------------------------------------------------------
# which bridge (stage count, SpeAttn tokens) produced a state file
# ---------------------------------------------------------------------------
# The logic lives in config.py (no torch there, so notebook Cell 4 can call it
# before anything is built); these names keep the call sites next to
# check_adv_mode. A v2 state has no record and counts as 3 stages / 8 groups.
def state_bridge_arch(st):
    import config as _C
    return _C.state_bridge_arch(st)


def check_bridge_arch(st, want=None):
    import config as _C
    return _C.check_bridge_arch(st, want)


# ---------------------------------------------------------------------------
# averaging
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# best-checkpoint selection
# ---------------------------------------------------------------------------
class BestCheckpoint:
    """Keep the single highest-scoring checkpoint. No gate, no early stop.

    Everything needed to survive a session disconnect lives in to_state() /
    from_state(): the incumbent score and episode, the number of
    evaluations, and the episode of the last improvement (logged only).
    """

    METRICS = {
        'IR_acc':   'target IR accuracy (few-shot labelled classes)',
        'R_acc':    'target R accuracy -- LEAKS the labels being evaluated',
        'source_R': 'source-domain R accuracy (source labels only, leak-free)',
    }

    # Recorded in every state file as 0 (= off), the value older codebases
    # used for "disabled", so old tooling reads these states correctly.
    PATIENCE = 0

    def __init__(self, root, metric, log=print, adv_mode='cond_warmup'):
        if metric not in self.METRICS:
            raise ValueError(f'CKPT_METRIC={metric!r} not in {list(self.METRICS)}')
        self.root = root
        self.metric = metric
        self.adv_mode = adv_mode
        self.log = log
        self.best_score = float('-inf')
        self.best_episode = -1
        self.last_improve_ep = None      # None until the first evaluation
        self.n_offers = 0

    # -- scoring ---------------------------------------------------------
    def score(self, R_acc, IR_acc, source_R=None):
        if self.metric == 'IR_acc':
            return float(IR_acc)
        if self.metric == 'R_acc':
            return float(R_acc)
        if source_R is None:
            raise ValueError("CKPT_METRIC='source_R' but no source_R was passed")
        return float(source_R)

    # -- the offer -------------------------------------------------------
    def offer(self, episode, model, R_acc, IR_acc, source_R=None):
        """Returns (improved, score). Writes best/ only on a strict improvement."""
        sc = self.score(R_acc, IR_acc, source_R)
        self.n_offers += 1                          # no gate: every evaluation counts
        if self.last_improve_ep is None:
            self.last_improve_ep = episode          # first evaluation (logging only)
        if sc > self.best_score:
            save_nets(model, self._dir())
            self.best_score = sc
            self.best_episode = int(episode)
            self.last_improve_ep = int(episode)
            return True, sc
        return False, sc

    def _dir(self):
        return os.path.join(self.root, 'best')

    # -- diagnostics -----------------------------------------------------
    def stalled_for(self, episode):
        """Episodes since the last improvement. Logged only; nothing stops on it."""
        if self.last_improve_ep is None:
            return 0
        return int(episode) - int(self.last_improve_ep)

    # -- persistence -----------------------------------------------------
    def to_state(self):
        return {'metric': self.metric,
                'adv_mode': self.adv_mode,
                'patience': self.PATIENCE,
                'best_score': (None if self.best_score == float('-inf')
                               else float(self.best_score)),
                'best_episode': int(self.best_episode),
                'last_improve_ep': (None if self.last_improve_ep is None
                                    else int(self.last_improve_ep)),
                'n_offers': int(self.n_offers)}

    def from_state(self, st):
        """Refuse a state written under a different selection config: resuming
        across a config change silently mixes two experiments."""
        if st.get('min_episode') not in (None, 0, 1):
            raise RuntimeError(
                f'checkpoint state was written with a checkpoint gate at episode '
                f'{st["min_episode"]}; this codebase has no gate (every evaluation '
                f'can be selected). Delete the seed directory to start fresh.')
        for k in ('metric',):
            if k in st and st[k] != getattr(self, k):
                raise RuntimeError(
                    f'checkpoint state has {k}={st[k]!r}, config says '
                    f'{getattr(self, k)!r}. Refusing to resume across a config '
                    f'change -- delete the seed directory to start fresh.')
        if st.get('patience') not in (None, 0, self.PATIENCE):
            raise RuntimeError(
                f'checkpoint state was written with patience={st["patience"]} ep; '
                f'this codebase has no early stopping and runs every seed to the '
                f'full budget. That run may have been stopped early and marked '
                f'done, so it is a different experiment. Remove this checkpoint '
                f'folder (train from scratch) or use the codebase that wrote it.')
        check_adv_mode(st, self.adv_mode)
        b = st.get('best_score')
        self.best_score = float('-inf') if b is None else float(b)
        self.best_episode = int(st.get('best_episode', -1))
        li = st.get('last_improve_ep')
        self.last_improve_ep = None if li is None else int(li)
        self.n_offers = int(st.get('n_offers', 0))
        # A state file claiming an incumbent with no best/ on disk is a torn
        # upload, not a resumable run.
        if self.best_episode >= 0 and not os.path.isdir(self._dir()):
            raise RuntimeError(
                f'state claims a best checkpoint at ep {self.best_episode + 1} '
                f'but {self._dir()} is missing -- copy the full seed '
                f'directory again or delete it to start fresh.')

    # -- final artifact --------------------------------------------------
    def materialise(self, model, out_dir, iter_id):
        """Load best/ into `model` and write it as stage1<iter>__*.pth.

        The encoder is restored from the live model (it was stripped on save
        and is frozen, hence bit-identical), so the artifact Stage 2 reads is
        a complete model.
        """
        if self.best_episode < 0:
            raise RuntimeError(
                'no checkpoint was ever admitted -- every evaluation scored -inf.')
        load_nets(model, self._dir(), strict=True, verbose=False)
        for name in model_names(model):
            torch.save(_net(model, name).state_dict(),
                       os.path.join(out_dir, f'stage1{iter_id}__{name}.pth'))
        self.log(f'[ckpt] final artifact = best checkpoint, {self.metric} '
                 f'{self.best_score:.4f} at ep {self.best_episode + 1} '
                 f'({self.n_offers} evaluations)')
        return self.best_episode
