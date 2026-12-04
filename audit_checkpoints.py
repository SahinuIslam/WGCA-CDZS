
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG  # noqa: E402

# Stage 2 loads everything except the discriminators (D_D, D_R, D_IR).
TRAINED = ['bridge', 'G_D', 'G_T', 'FS', 'C_R', 'C_IR', 'projector']
SKIPPED = list(CFG.ADV_DISCRIMINATORS)


def audit_seed(path, seed):
    present, missing = [], []
    for name in TRAINED:
        f = os.path.join(path, f'stage1{seed}__{name}.pth')
        (present if os.path.exists(f) else missing).append(name)
    mat = os.path.join(path, f'best_{seed}.mat')
    state = os.path.join(path, f'_state_{seed}.json')
    return dict(present=present, missing=missing,
                mat=os.path.exists(mat), state=os.path.exists(state))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--path', default=None)
    ap.add_argument('--seeds', type=int, nargs='+', default=None)
    a = ap.parse_args()

    path = a.path or CFG.checkpoints_path()
    seeds = a.seeds if a.seeds is not None else list(range(CFG.N_SEEDS))

    print(f'checkpoint dir : {path}')
    if not os.path.isdir(path):
        print('  !! directory does not exist -- any Stage 2 run against it used '
              'random weights for every module.')
        return 1
    print(f'seeds          : {seeds}')
    print(f'expected/seed  : {len(TRAINED)} files  {TRAINED}')
    print(f'(not loaded by Stage 2 by design: {SKIPPED})')
    print()

    hdr = f'{"seed":>5} {"weights":>9} {"best_*.mat":>11} {"_state":>7}  verdict'
    print(hdr); print('-' * len(hdr))

    trustworthy, suspect, absent = [], [], []
    for s in seeds:
        r = audit_seed(path, s)
        n = len(r['present'])
        if n == len(TRAINED):
            verdict = 'OK - handoff possible'
            trustworthy.append(s)
        elif n == 0:
            verdict = 'RANDOM WEIGHTS - no Stage 1 output'
            absent.append(s)
        else:
            verdict = f'PARTIAL - missing {r["missing"]}'
            suspect.append(s)
        print(f'{s:>5} {n:>4}/{len(TRAINED):<4} {str(r["mat"]):>11} '
              f'{str(r["state"]):>7}  {verdict}')

    print()
    print('=' * 68)
    if absent or suspect:
        print('VERDICT: at least one seed could NOT have loaded a full checkpoint.')
        if absent:
            print(f'  seeds with NO Stage 1 weights at all : {absent}')
            print('    -> any Stage 2 metric reported for these came from random init.')
        if suspect:
            print(f'  seeds with a PARTIAL handoff         : {suspect}')
            print('    -> some modules were trained, others random. Metrics are not')
            print('       interpretable; do not report them.')
        print()
        print('  Re-run Stage 1 for those seeds, then Stage 2. With the fix in place')
        print('  load_networks(strict=True) now raises rather than continuing.')
    else:
        print('VERDICT: every requested seed has a complete set of Stage 1 weights.')
        print('  A Stage 2 run against this directory could have loaded real weights.')
        print()
        print('  NOTE: file presence is necessary, not sufficient. It does not prove')
        print('  the weights were trained -- a checkpoint saved at episode 0 exists')
        print('  and deserialises fine. The new load_networks compares parameters')
        print('  before/after and marks that case "loaded-identical"; run Stage 2 and')
        print('  let verify_checkpoint_loaded() make the final call.')
    print('=' * 68)
    return 0


if __name__ == '__main__':
    sys.exit(main())
