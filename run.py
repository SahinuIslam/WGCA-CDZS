
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

REPO = os.path.dirname(os.path.abspath(__file__))
CODEBASE = 'WGCA-CDZS'
REF = 'transformer3g8'


def parse():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', help='IP | SA | KSC | HanChuan | HongHu | LongKou | Houston '
                                     '(default: config.TARGET)')
    ap.add_argument('--seed-index', type=int, help='index into config.SEEDS (default: config.SEED_INDEX)')
    ap.add_argument('--data-root', help='data folder (default: Data/ next to this file)')
    ap.add_argument('--hypersl-ckpt', help='HyperSL checkpoint (default: '
                                           'HyperSL_weights/10_base_mask95_checkpoint.pt next to this file)')
    ap.add_argument('--ckpt', help="this seed's checkpoint folder or zip, copied into ckpt_GCC/")
    ap.add_argument('--logs', help='folder for the s1_/s2_ logs and pip_freeze.txt (default: logs/)')
    ap.add_argument('--no-stage1', action='store_true', help='do not run Stage 1 (RUN_STAGE1 = False)')
    ap.add_argument('--no-stage2', action='store_true', help='do not run Stage 2 (RUN_STAGE2 = False)')
    ap.add_argument('--no-compare', action='store_true', help='skip the Cell 10 / Cell 11 comparisons')
    ap.add_argument('--compare-with', nargs='*', default=[],
                    help='extra folders with run records of other arms for compare_backbones.py')
    return ap.parse_args()


args = parse()
for _key, _value in (('WGCA_TARGET', args.target),
                     ('WGCA_SEED_INDEX', args.seed_index),
                     ('WGCA_DATA_ROOT', args.data_root and os.path.abspath(args.data_root)),
                     ('WGCA_HYPERSL_CKPT', args.hypersl_ckpt and os.path.abspath(args.hypersl_ckpt))):
    if _value is not None:
        os.environ[_key] = str(_value)
sys.path.insert(0, REPO)
import config as C  # noqa: E402

try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    pass

RUN_STAGE1 = not args.no_stage1
RUN_STAGE2 = not args.no_stage2
LOGS = os.path.abspath(args.logs) if args.logs else C.LOG_ROOT
os.makedirs(LOGS, exist_ok=True)

BACKBONE = C.backbone_label()
SEED_TAG = C.seed_tag()
KM = 'warm' if C.KMEANS_WARM_START else 'fresh'
ARM_TAG = (f"fus-{C.FUSION.replace('_', '')}_n{int(C.S2_L2_NORM)}_bb-{BACKBONE}"
           f"_adv-{C.ADV_MODE.replace('_', '')}"
           f"_dec-{'lastbatch' if C.S2_FINAL_KMEANS == 'last_batch' else 'refitall'}"
           f"{SEED_TAG}")
S1LOG = f'{LOGS}/s1_{C.TARGET.lower()}_seed{C.SEED_INDEX}_{BACKBONE}_adv-{C.ADV_MODE}{SEED_TAG}.log'
S2LOG = f'{LOGS}/s2_{C.TARGET.lower()}_seed{C.SEED_INDEX}_rng-{C.RNG_FIX}_km-{KM}_{ARM_TAG}.log'


def banner(title):
    print(f'\n{"=" * 78}\n{title}\n{"=" * 78}', flush=True)


def tee(cmd, log):
    """Run cmd in this folder; its output goes to the screen and to log."""
    with open(log, 'wb') as f:
        p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        fd = p.stdout.fileno()
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            f.write(chunk)
            f.flush()
        return p.wait()


# ---- Cell 2 + 3 : environment -----------------------------------------------
def environment():
    banner('environment (notebook Cell 2 + 3)')
    with open(f'{LOGS}/pip_freeze.txt', 'w') as f:
        subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=f, stderr=subprocess.DEVNULL)
    check = ('import sys, torch, torch.nn as nn; '
             'print("training python", sys.version.split()[0], "| torch", torch.__version__); '
             'print(torch.__version__, torch.cuda.get_device_name(0)); '
             'a = nn.MultiheadAttention(128, 4, batch_first=True).cuda(); x = torch.randn(2, 81, 128).cuda(); '
             'print(tuple(a(x, x, x, need_weights=False)[0].shape)); '
             's = nn.MultiheadAttention(16, 4, batch_first=True).cuda(); y = torch.randn(2, 8, 16).cuda(); '
             'print(tuple(s(y, y, y, need_weights=False)[0].shape))')
    r = subprocess.run([sys.executable, '-c', check], cwd=REPO)
    assert r.returncode == 0, 'environment check failed (a CUDA GPU and torch are needed)'
    print(f'pip freeze written to {LOGS}/pip_freeze.txt')


# ---- Cell 4 : config + checkpoints -----------------------------------------
def check_config():
    banner('config (notebook Cell 4)')
    assert C.RNG_FIX in ('none', 'p1', 'p23', 'all'), C.RNG_FIX
    assert C.FUSION == 'att' and C.S2_L2_NORM, 'the protocol is attention fusion + L2-normalised Stage 2 inputs'
    assert getattr(C, 'CODEBASE', None) == CODEBASE, (
        f'config.py is codebase {getattr(C, "CODEBASE", "(older, unmarked)")!r}, '
        f'this runner is for {CODEBASE!r}')
    assert not hasattr(C, 'CKPT_MIN_EPISODE'), 'config.py still has the checkpoint gate -- wrong codebase'
    assert not hasattr(C, 'CKPT_PATIENCE'), 'config.py still has CKPT_PATIENCE -- wrong codebase'
    assert (C.SEQ_BACKBONE, C.ADV_MODE) == ('transformer', 'cond_entropy'), (C.SEQ_BACKBONE, C.ADV_MODE)
    assert C.EPISODES == 10000, f'EPISODES={C.EPISODES}, expected the full 10000'
    assert C.backbone_tag() == '_attn3g8', (
        f'config.py builds {C.backbone_tag()!r} ({C.bridge_desc()}), this runner is for _attn3g8')
    C.dataset()
    print(C.summary())


def check_state(st, where):
    c = st.get('ckpt', {})
    am = st.get('adv_mode') or c.get('adv_mode') or 'cond_warmup'
    assert am == C.ADV_MODE, (f'{where} was trained with ADV_MODE={am!r}, this run is '
                              f'{C.ADV_MODE!r}. Use the checkpoint for this arm, or none '
                              f'to run Stage 1 for it.')
    assert c.get('patience') in (None, 0), (
        f'{where} was trained with patience={c.get("patience")} ep (may have stopped early). '
        f'This codebase always runs all {C.EPISODES} episodes -- train from scratch.')
    C.check_bridge_arch(st)
    print(f'bridge of the checkpoint: {C.state_bridge_arch(st)} -- matches config')
    C.check_seed(st)
    print(f'seed of the checkpoint: {C.state_seed(st)} -- matches config')
    C.check_no_gate(st)
    print('checkpoint gate of the checkpoint: none -- matches config')


def copy_checkpoint(src, dst):
    src = os.path.abspath(src)
    assert os.path.exists(src), f'--ckpt {src} does not exist'
    assert not os.path.exists(f'{dst}/_state_0.json'), (
        f'{dst} already holds a checkpoint. Delete that folder first, or run without --ckpt '
        f'to use it.')
    tmp = None
    try:
        if os.path.isfile(src) and zipfile.is_zipfile(src):
            tmp = tempfile.mkdtemp()
            with zipfile.ZipFile(src) as z:
                z.extractall(tmp)
            src = tmp
        name = os.path.basename(dst)
        inner = src if os.path.exists(f'{src}/_state_0.json') else f'{src}/{name}'
        if not os.path.isdir(inner):
            hits = glob.glob(f'{glob.escape(src)}/**/{name}/_state_0.json', recursive=True)
            if len(hits) == 1:
                inner = os.path.dirname(hits[0])
        assert os.path.isdir(inner) and os.path.exists(f'{inner}/_state_0.json'), (
            f'cannot find {name}/ with a _state_0.json inside {args.ckpt} -- wrong checkpoint?')
        with open(f'{inner}/_state_0.json') as f:
            check_state(json.load(f), args.ckpt)
        shutil.copytree(inner, dst, dirs_exist_ok=True)
        print(f'copied {args.ckpt} -> {dst}')
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def checkpoints():
    dst = C.checkpoints_path()
    if args.ckpt:
        copy_checkpoint(args.ckpt, dst)
    sf = f'{dst}/_state_0.json'
    if os.path.exists(sf):
        with open(sf) as f:
            st = json.load(f)
        if not args.ckpt:
            check_state(st, dst)
        c = st.get('ckpt', {})
        print(f'\nresuming: episode {st["episode"] + 1}, done={st.get("done")}, '
              f'best {st.get("metric")} {c.get("best_score")} @ ep {(c.get("best_episode") or 0) + 1}, '
              f'live/ {os.path.isdir(dst + "/live")}  best/ {os.path.isdir(dst + "/best")}')
    else:
        print('\nno prior checkpoint -- Stage 1 starts from scratch')
        assert RUN_STAGE1, '--no-stage1 was given but there is no checkpoint to load (use --ckpt)'
    if os.path.exists(f'{dst}/run_record.json'):
        print('run record carried over: run_record.json (Stage 1/2 will add to it)')
    print(f'\nSEED_INDEX={C.SEED_INDEX} (seed {C.SEEDS[C.SEED_INDEX]})  TARGET={C.TARGET}  '
          f'BACKBONE={BACKBONE} ({C.bridge_desc()})  ADV_MODE={C.ADV_MODE}  '
          f'EPISODES={C.EPISODES} (no early stopping, no gate)  FUSION={C.FUSION}  '
          f'S2_L2_NORM={C.S2_L2_NORM}\nckpt dir={dst}\nlogs={LOGS}')
    return dst


# ---- Cell 5 : preflight ----------------------------------------------------
def preflight():
    if not os.path.exists(C.CHIKUSEI_IMDB):
        banner('Chikusei source patches (prepare_chikusei.py, once)')
        r = subprocess.run([sys.executable, '-u', 'prepare_chikusei.py'], cwd=REPO)
        assert r.returncode == 0, 'prepare_chikusei.py failed -- nothing is started'
    banner('preflight (notebook Cell 5)')
    r = subprocess.run([sys.executable, 'preflight.py'], cwd=REPO)
    assert r.returncode == 0, 'preflight failed -- nothing is started'


# ---- Cell 6 : Stage 1 ------------------------------------------------------
def stage1():
    banner('Stage 1 (notebook Cell 6)')
    if RUN_STAGE1:
        rc = tee([sys.executable, '-u', 'run_stage1.py'], S1LOG)
        assert rc == 0, f'stage 1 failed ({rc})'
    else:
        print('--no-stage1 -- using the checkpoint as it is')


# ---- Cell 7 : summarise Stage 1 --------------------------------------------
def summarise_stage1(dst):
    banner('Stage 1 summary (notebook Cell 7)')
    with open(f'{dst}/_state_0.json') as f:
        st = json.load(f)
    c, art = st.get('ckpt', {}), st.get('artifact', {})
    print(f'adv mode     : {st.get("adv_mode")}   backbone: {st.get("seq_backbone")}')
    print(f'bridge       : {st.get("bridge_arch")}')
    print(f'seed         : {st.get("seed")} (index {st.get("seed_index")})')
    print(f'stop reason  : {st.get("stop_reason")}   (patience {c.get("patience")} = off)')
    print(f'last episode : {st["episode"] + 1}   done: {st.get("done")}')
    print(f'best ckpt    : {c.get("best_score")} @ ep {(c.get("best_episode") or 0) + 1} '
          f'({c.get("n_offers")} evaluations, no gate)')
    print(f'artifact     : ep {art.get("episode")}  R {art.get("R_acc")}  IR {art.get("IR_acc")}')

    if not os.path.exists(S1LOG):
        return
    with open(S1LOG, errors='replace') as f:
        t = f.read()
    print('\nrebuilt cache :', 'adj time:' in t)
    print('placeholder   :', 'PLACEHOLDER' in t)
    for pat in (r'^\s*\[seed\].*', r'^\s*\[split\].*', r'^\s*\[wave\].*', r'^\s*\[adj\].*',
                r'^\s*\[WGCA-CDZS\] adversary.*', r'^\s*\[resume\].*',
                r'^\s*\[ckpt\] (?:no gate|BEST CHECKPOINT|LAST ITERATE|selection effect|final artifact).*',
                r'^\s*\[stop\].*', r'^\s*\[(?:runlog|bench|backbone)\].*'):
        for m in re.findall(pat, t, re.M):
            print(' ', m.strip())

    w = [(int(e), float(x), float(y), float(z)) for e, x, y, z in re.findall(
        r'^ep\s+(\d+)/\d+.*\| w rt_s ([\d.]+) irt_s ([\d.]+) irt_t ([\d.]+)', t, re.M)]
    if w:
        print('\nTest 2 weights   ep     rt_s   irt_s   irt_t')
        marks = {w[0][0], w[-1][0]} | {e for e, *_ in w if e in (100, 200, 500, 1000, 2000, 5000)}
        for e, x, y, z in w:
            if e in marks:
                print(f'               {e:>6}  {x:6.3f}  {y:6.3f}  {z:6.3f}')
        hit = next((e for e, x, y, z in w if min(x, y, z) >= 0.9), None)
        print(f'  first window with every stream >= 0.9: ep {hit}')


# ---- Cell 8 : Stage 2 ------------------------------------------------------
def stage2():
    banner('Stage 2 (notebook Cell 8)')
    if not RUN_STAGE2:
        print('--no-stage2')
        return 0
    rc = tee([sys.executable, '-u', '-W', 'ignore::UserWarning', 'run_stage2.py'], S2LOG)
    print('stage 2 exit', rc, '| arm', C.RNG_FIX, KM, ARM_TAG, '| log', S2LOG)
    return rc


# ---- Cell 9 : summarise Stage 2 --------------------------------------------
def summarise_stage2():
    banner('Stage 2 summary (notebook Cell 9)')
    if not os.path.exists(S2LOG):
        print(f'no Stage 2 log yet ({S2LOG})')
        return
    with open(S2LOG, errors='replace') as f:
        t = f.read()

    def show(pat):
        for m in re.findall(pat, t, re.M):
            print(' ', m.strip())

    print('rebuilt cache :', 'adj time:' in t)
    print('placeholder   :', 'PLACEHOLDER' in t)
    print('\n===== Step A: feature scale =====')
    show(r'^\s*\[(?:norm|rownorm)\].*')
    print('\n===== setup =====')
    show(r'^\s*\[seed\].*'); show(r'^\s*\[adv\].*'); show(r'^\s*\[stage2\].*')
    show(r'^\s*\[rng\].*'); show(r'^\s*\[km\].*'); show(r'^\s*\[adj\].*')
    print('\n===== split =====')
    show(r'^\s*\[split\].*')
    print('\n===== Stage 1 handoff =====')
    show(r'^\s*Pre [Tt]esting:.*')
    print('\n===== ABLATION TABLE (WMCA / CGR, R and ALL) =====')
    show(r'^\s*\[ablation\].*')
    print('\n===== reported R (CGR) =====')
    show(r'^R_task partition.*'); show(r'^\s*\[R\].*'); show(r'^\s*\[occupancy\] final test.*')
    show(r'^R_task average.*')
    print('\n===== the other decode (COMPARISON ONLY, not reported) =====')
    show(r'^\s*\[cmp\].*')
    print('\n===== run record + bridge benchmark =====')
    show(r'^\s*\[(?:runlog|bench|backbone)\].*')
    print('\n===== IR and ALL =====')
    show(r'^IR_task average.*'); show(r'^average (?:OA|AA|kappa).*')
    show(r'^\s*seed \d+ overall.*')

    pre = re.search(r'Pre [Tt]esting:.*IR_accuracy : ([\d.]+)', t)
    ir = re.search(r'^IR_task average OA: ([\d.]+)', t, re.M)
    if pre and ir:
        print('\nIR unchanged by Stage 2 :', abs(float(pre.group(1)) - float(ir.group(1))) < 0.006)

    print('\n===== classification maps (PDF) =====')
    show(r'^\s*\[map\].*')
    m = re.search(r'^\[map\] wrote (.+?)/ :', t, re.M)
    if m and os.path.isdir(m.group(1)):
        for name in sorted(os.listdir(m.group(1))):
            print('  ', os.path.join(m.group(1), name))
    else:
        print('no "[map] wrote" line -- the map step did not finish (see the end of the Stage 2 log)')


# ---- Cell 10 : compare the Stage 2 arms run so far -------------------------
def compare_arms():
    banner('Stage 2 arms for this seed (notebook Cell 10)')
    row = re.compile(r'^\[ablation\] (WMCA|CGR)\s+\S.*?\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+'
                     r'([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$', re.M)
    found = []
    for log in glob.glob(f'{glob.escape(LOGS)}/s2_{C.TARGET.lower()}_seed{C.SEED_INDEX}_rng-*_km-*{SEED_TAG}.log'):
        m = re.search(r'_rng-([a-z0-9]+)_km-([a-z]+)(?:_(\S+))?\.log$', log)
        arm = f'{m.group(1)}/{m.group(2)}' + (f'/{m.group(3)}' if m.group(3) else '')
        with open(log, errors='replace') as f:
            t = f.read()
        rows = {r.group(1): tuple(float(r.group(i)) for i in range(2, 8)) for r in row.finditer(t)}
        km = re.search(r'^\s*\[km\] warm fits.*$', t, re.M)
        found.append((arm, rows, km.group(0).strip() if km else ''))

    if not found:
        print('no arm logs yet -- run Stage 2 first')
        return
    print(f'{C.TARGET} SEED_INDEX={C.SEED_INDEX}\n')
    print(f'{"arm":30} {"row":6} {"R OA":>7} {"R AA":>7} {"R kap":>7} {"ALL OA":>7} {"ALL AA":>7} {"ALL kap":>8}')
    for arm, rows, _ in sorted(found):
        for name in ('WMCA', 'CGR'):
            if name in rows:
                print(f'{arm:30} {name:6} ' + ' '.join(f'{x:7.2f}' for x in rows[name]))
    print()
    for arm, _, km in sorted(found):
        if km:
            print(f'{arm:30} {km}')
    print('\nWMCA must be IDENTICAL across arms with the same fus-*, bb-* AND adv-* tags (same\n'
          'Stage 1); it differs between fusion / backbone / adversary arms because Stage 1 differs.')
    print('Under warm start, "cold starts" should be 1 and the centroid shift should')
    print('shrink from the first 20 fits to the last 20 as the embedding settles.')


# ---- Cell 11 : this arm vs a reference arm ---------------------------------
def compare_backbones():
    banner(f'paired comparison, --ref {REF} (notebook Cell 11)')
    out = f'{REPO}/backbone_report'
    roots = [REPO] + [os.path.abspath(p) for p in args.compare_with]
    r = subprocess.run([sys.executable, 'compare_backbones.py', '--ref', REF, *roots, '--out', out], cwd=REPO)
    print('\ncompare exit', r.returncode, '(1 = nothing paired yet) | report:',
          f'{out}/backbone_comparison.md')


def main():
    environment()
    check_config()
    dst = checkpoints()
    preflight()
    stage1()
    summarise_stage1(dst)
    rc = stage2()
    summarise_stage2()
    if not args.no_compare:
        compare_arms()
        compare_backbones()
    sys.exit(1 if rc else 0)


if __name__ == '__main__':
    main()
