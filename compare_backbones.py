
import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

DEFAULT_ROOTS = ['.']
REF = 'mamba'          # reference arm's backbone label; set from --ref in main()

# (key, label, better)  better: +1 higher is better, -1 lower is better, 0 neutral
METRICS = [
    ('cgr_R_OA',    'CGR  R OA',              +1),
    ('cgr_R_AA',    'CGR  R AA',              +1),
    ('cgr_R_kappa', 'CGR  R kappa',           +1),
    ('cgr_ALL_OA',  'CGR  ALL OA',            +1),
    ('cgr_ALL_AA',  'CGR  ALL AA',            +1),
    ('cgr_ALL_kappa', 'CGR  ALL kappa',       +1),
    ('wmca_R_OA',   'WMCA R OA',              +1),
    ('wmca_R_AA',   'WMCA R AA',              +1),
    ('wmca_R_kappa', 'WMCA R kappa',          +1),
    ('wmca_ALL_OA', 'WMCA ALL OA',            +1),
    ('IR_OA',       'IR OA (C_IR)',           +1),
    ('s1_best_IR',  'S1 selected IR_acc',     +1),
    ('s1_best_R',   'S1 best-ckpt R',         +1),
    ('s1_best_ep',  'S1 best episode',         0),
    ('s1_episodes', 'S1 episodes run',         0),
    ('largest_cluster_pct', 'largest R cluster %', -1),
    ('sec_per_ep',  'S1 s / episode',         -1),
    ('peak_train_mb', 'S1 peak train MB',     -1),
    ('bench_fwd_ms', 'bridge fwd ms',         -1),
    ('bench_fwd_bwd_ms', 'bridge fwd+bwd ms', -1),
    ('bench_peak_mb', 'bridge act. MB',       -1),
    ('seq_params',  'seq-stage params',        0),
    ('bridge_params', 'trainable bridge params', 0),
]
HEADLINE = ['cgr_R_OA', 'cgr_R_AA', 'cgr_R_kappa', 'wmca_R_OA', 's1_best_IR',
            'sec_per_ep', 'bench_fwd_bwd_ms']


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def find_files(paths):
    out = []
    for p in paths:
        p = os.path.expanduser(p)
        if os.path.isfile(p):
            out.append(p)
        elif os.path.isdir(p):
            for pat in ('runlog_*.json', 'run_record.json'):
                out += glob.glob(os.path.join(p, '**', pat), recursive=True)
    return sorted(set(os.path.abspath(f) for f in out))


def deep_merge(a, b):
    """b wins; dicts merge recursively, everything else is replaced."""
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_runs(files):
    """{(target, seed_index, seed, adv_mode, label): merged record}. Several files for one run
    (the seed-dir copy, the runlogs copy, Stage 1 and Stage 2 sessions) are
    merged oldest-first, so the most recent write of each field wins."""
    groups = defaultdict(list)
    for f in files:
        try:
            with open(f) as fh:
                r = json.load(fh)
        except Exception as e:
            print(f'  skip {f}: {e}', file=sys.stderr)
            continue
        m = r.get('meta') or {}
        if not {'target', 'seed_index', 'label'} <= m.keys():
            continue
        groups[(m['target'], int(m['seed_index']), m.get('seed'),
                m.get('adv_mode', 'cond_warmup'), m['label'])].append((r.get('updated', ''), f, r))
    runs = {}
    for key, items in groups.items():
        rec = {}
        for _, _, r in sorted(items, key=lambda t: t[0]):
            rec = deep_merge(rec, r)
        rec['_files'] = [f for _, f, _ in items]
        runs[key] = rec
    return runs


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def pick_bench(rec, gpu=None):
    b = rec.get('bench') or {}
    if gpu and gpu in b:
        return b[gpu]
    return next(iter(b.values()), None) if b else None


def metrics(rec, s2_arm, bench_gpu=None):
    v = {}
    s1 = rec.get('stage1') or {}
    best = s1.get('best') or {}
    v['s1_best_IR'] = s1.get('best_score')
    v['s1_best_R'] = best.get('R')
    v['s1_best_ep'] = s1.get('best_episode')
    v['s1_episodes'] = s1.get('episodes_run')
    sess = [s for s in s1.get('sessions', []) if s.get('episodes')]
    if sess:
        v['sec_per_ep'] = sum(s['seconds'] for s in sess) / sum(s['episodes'] for s in sess)
        v['peak_train_mb'] = max(s.get('peak_train_mb', 0) for s in sess)
    s2 = (rec.get('stage2') or {}).get(s2_arm) if s2_arm else None
    if s2:
        for row, pre in (('CGR', 'cgr'), ('WMCA', 'wmca')):
            for k in ('R_OA', 'R_AA', 'R_kappa', 'ALL_OA', 'ALL_AA', 'ALL_kappa'):
                v[f'{pre}_{k}'] = (s2.get(row) or {}).get(k)
        v['IR_OA'] = s2.get('IR_OA')
        v['largest_cluster_pct'] = s2.get('largest_cluster_pct')
    b = pick_bench(rec, bench_gpu)
    if b:
        v['bench_fwd_ms'] = b.get('fwd_ms')
        v['bench_fwd_bwd_ms'] = b.get('fwd_bwd_ms')
        v['bench_peak_mb'] = b.get('peak_mb')
    mo = rec.get('model') or {}
    v['seq_params'] = mo.get('seq_stages')
    v['bridge_params'] = mo.get('bridge_trainable')
    return {k: (float(x) if x is not None else None) for k, x in v.items()}


def s2_arms(rec):
    return set((rec.get('stage2') or {}).keys())


def gpus(rec):
    return {s.get('gpu') for s in (rec.get('stage1') or {}).get('sessions', []) if s.get('gpu')}


def _sk(key):
    """Sort key for run / seed tuples that may hold a None seed value."""
    return tuple((-1 if x is None else x) if not isinstance(x, str) else x for x in key)


def _seed_str(si, sv):
    return f'seed{si} (={sv})'


def strip_backbone(summary):
    return (summary or '').split('| backbone=')[0].strip()


# ---------------------------------------------------------------------------
# statistics (scipy optional)
# ---------------------------------------------------------------------------
def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, 0
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else float('nan')
    return m, sd, len(xs)


def paired_stats(d):
    """d: list of deltas. mean, sd, 95% CI half-width (t), Wilcoxon p."""
    m, sd, n = mean_sd(d)
    ci, p = None, None
    if n > 1:
        try:
            from scipy import stats
            ci = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
            if n >= 5 and any(x != 0 for x in d):
                p = float(stats.wilcoxon(d).pvalue)
        except Exception:
            ci = 1.96 * sd / math.sqrt(n)
    return m, sd, ci, p, n


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return '—'
    if abs(x) >= 1e4:
        return f'{x:,.0f}'
    return f'{x:.{nd}f}'


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='*', help='files or folders (default: .)')
    ap.add_argument('--out', default='.', help='folder for the report and CSVs')
    ap.add_argument('--target', help='only this target')
    ap.add_argument('--s2-arm', help='Stage 2 arm key to compare (default: the arm shared by most pairs)')
    ap.add_argument('--ref', default='mamba',
                    help="reference arm's backbone label (default mamba; 'transformer' = the "
                         "v2 Transformer, 3 stages x 8 groups, to pair v3 arms against)")
    ap.add_argument('--include-failed', action='store_true',
                    help='keep pairs that fail a check (different split / config / Stage 2 inputs)')
    a = ap.parse_args()
    global REF
    REF = a.ref

    roots = a.paths or [p for p in DEFAULT_ROOTS if os.path.isdir(p)]
    files = find_files(roots)
    runs = load_runs(files)
    if a.target:
        runs = {k: v for k, v in runs.items() if k[0] == a.target}
    print(f'{len(files)} record file(s) -> {len(runs)} run(s)')
    if not runs:
        print('nothing to compare yet (no runlog_*.json / run_record.json found)')
        return 1

    os.makedirs(a.out, exist_ok=True)

    # every run, long format + curves ------------------------------------
    with open(os.path.join(a.out, 'backbone_runs_long.csv'), 'w', newline='') as f, \
         open(os.path.join(a.out, 'backbone_curves.csv'), 'w', newline='') as g:
        w, wc = csv.writer(f), csv.writer(g)
        w.writerow(['target', 'seed_index', 'seed', 'adv_mode', 'backbone', 's2_arm', 'metric', 'value'])
        wc.writerow(['target', 'seed_index', 'seed', 'adv_mode', 'backbone', 'episode',
                     'R_acc', 'R_di_acc', 'IR_acc', 'IR_di_acc'])
        for (t, si, sv, adv, lab), rec in sorted(runs.items(), key=lambda kv: _sk(kv[0])):
            for arm in sorted(s2_arms(rec)) or [None]:
                for k, x in metrics(rec, arm).items():
                    if x is not None:
                        w.writerow([t, si, rec['meta'].get('seed'), adv, lab, arm or '', k, x])
            for row in (rec.get('stage1') or {}).get('eval_history') or []:
                wc.writerow([t, si, sv, adv, lab] + list(row))

    # pairs ---------------------------------------------------------------
    by_seed = defaultdict(dict)
    for (t, si, sv, adv, lab), rec in runs.items():
        by_seed[(t, si, sv, adv)][lab] = rec

    pairs = []          # (target, seed_index, adv_mode, label, ref rec, other rec, s2 arm, seed)
    unpaired = []
    for (t, si, sv, adv), arms in sorted(by_seed.items(), key=lambda kv: _sk(kv[0])):
        others = [l for l in arms if l != REF]
        if REF not in arms or not others:
            unpaired.append(f'{t} {_seed_str(si, sv)} [{adv}]: only {sorted(arms)}')
            continue
        for lab in others:
            pairs.append([t, si, adv, lab, arms[REF], arms[lab], None, sv])

    if not pairs:
        print('no seed has BOTH backbones under the same ADV_MODE yet:')
        for u in unpaired:
            print('  ', u)
        return 1

    # Stage 2 arm: given, or the one most pairs share
    common_count = defaultdict(int)
    for p in pairs:
        for arm in s2_arms(p[4]) & s2_arms(p[5]):
            common_count[arm] += 1
    chosen = a.s2_arm or (max(common_count, key=common_count.get) if common_count else None)
    for p in pairs:
        p[6] = chosen if chosen in (s2_arms(p[4]) & s2_arms(p[5])) else None

    # checks --------------------------------------------------------------
    # FAIL = the pair is not a controlled comparison; excluded from the tables
    # unless --include-failed. WARN / note = reported, pair kept.
    checks = []
    failed = set()
    for t, si, adv, lab, m, o, arm, sv in pairs:
        tag = f'{t} {_seed_str(si, sv)} [{adv}] ({lab})'
        n_before = sum(c.startswith('FAIL') for c in checks)
        if (m['meta'].get('split') and o['meta'].get('split')
                and m['meta']['split'] != o['meta']['split']):
            checks.append(f'FAIL {tag}: IR/R split differs between arms')
        if strip_backbone(m['meta'].get('summary')) != strip_backbone(o['meta'].get('summary')):
            checks.append(f'FAIL {tag}: config differs beyond the backbone '
                          f'(compare the [cfg] lines)')
        for who, r in ((REF, m), (lab, o)):
            s1 = r.get('stage1') or {}
            if not s1.get('done'):
                checks.append(f'WARN {tag}: {who} Stage 1 not finished')
            if s1.get('backfilled_from'):
                checks.append(f'note {tag}: {who} Stage 1 trained before run records '
                              f'(scores from {s1["backfilled_from"]}, no timing)')
        if arm is None:
            checks.append(f'WARN {tag}: no Stage 2 arm shared by both -> Stage 2 rows empty')
        else:
            hm = ((m['stage2'][arm].get('cache') or {}).get('aug_md5'))
            ho = ((o['stage2'][arm].get('cache') or {}).get('aug_md5'))
            if hm and ho and hm != ho:
                checks.append(f'FAIL {tag}: Stage 2 R-pixel cache differs (aug_md5) -> '
                              f'Stage 2 inputs are not the same pixels/views')
            for who, r in ((REF, m), (lab, o)):
                if (r['stage2'][arm].get('cache') or {}).get('aug_rebuilt'):
                    checks.append(f'WARN {tag}: {who} Stage 2 REBUILT the cache '
                                  f'(rebuilt=True) -> Stage 2 RNG path differs')
        gm, go = gpus(m), gpus(o)
        if gm and go and gm != go:
            checks.append(f'WARN {tag}: Stage 1 GPUs differ ({sorted(gm)} vs {sorted(go)}) '
                          f'-> s/episode not comparable')
        bm, bo = set((m.get('bench') or {})), set((o.get('bench') or {}))
        if bm and bo and not (bm & bo):
            checks.append(f'WARN {tag}: bridge benchmarks ran on different GPUs '
                          f'({sorted(bm)} vs {sorted(bo)})')
        if sum(c.startswith('FAIL') for c in checks) > n_before:
            failed.add((t, si, adv, lab, sv))
    excluded = [] if a.include_failed else sorted(failed, key=_sk)
    pairs = [p for p in pairs if (*p[:4], p[7]) not in excluded]

    # collect values ------------------------------------------------------
    table = defaultdict(lambda: defaultdict(list))   # (t, adv, lab) -> metric -> [(si, mv, ov)]
    for t, si, adv, lab, m, o, arm, sv in pairs:
        shared_gpu = next(iter(set(m.get('bench') or {}) & set(o.get('bench') or {})), None)
        mv, ov = metrics(m, arm, shared_gpu), metrics(o, arm, shared_gpu)
        for key, _, _ in METRICS:
            table[(t, adv, lab)][key].append(((si, sv), mv.get(key), ov.get(key)))

    with open(os.path.join(a.out, 'backbone_pairs.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['target', 'adv_mode', 'arm', 'seed_index', 'seed', 'metric']
                   + (['mamba', 'transformer'] if REF == 'mamba' else [f'ref_{REF}', 'arm_value'])
                   + ['delta'])
        for (t, adv, lab), mets in sorted(table.items()):
            for key, rows in mets.items():
                for (si, sv), mv, ov in rows:
                    d = (ov - mv) if (mv is not None and ov is not None) else None
                    w.writerow([t, adv, lab, si, sv, key, mv, ov, d])

    # report --------------------------------------------------------------
    L = [f'# {REF} vs other arms — paired comparison', '',
         f'Records: {len(files)} file(s), {len(runs)} run(s), {len(pairs)} paired seed(s) '
         f'in the tables.  ',
         f'Stage 2 arm compared: `{chosen}`  ',
         f'Δ = arm − {REF}. sd = sample sd (ddof 1). 95% CI = t-interval on the paired Δ. '
         'p = Wilcoxon signed-rank on the paired Δ (n ≥ 5). '
         '"arm better" = seeds where the arm wins (higher accuracy, lower time/memory).', '']
    L += ['## Checks', '']
    L += [f'- {c}' for c in checks] or ['- all paired seeds: same split, same config apart from the '
                                         'backbone, same Stage 2 inputs, cached Stage 2 graph']
    if excluded:
        L += ['', '**Excluded from the tables** (a FAIL above; `--include-failed` keeps them): '
              + ', '.join(f'{t} {_seed_str(si, sv)} [{adv}] ({lab})'
                          for t, si, adv, lab, sv in excluded)]
    if unpaired:
        L += ['', 'Not paired yet: ' + '; '.join(unpaired)]

    for (t, adv, lab), mets in sorted(table.items()):
        n = len(next(iter(mets.values())))
        L += ['', f'## {t} [{adv}]: {REF} vs {lab} ({n} paired seed{"s" if n != 1 else ""})', '',
              f'| metric | {REF} mean ± sd | {lab} mean ± sd | Δ mean ± sd | 95% CI of Δ | arm better | p |',
              '|---|---|---|---|---|---|---|']
        for key, label, better in METRICS:
            rows = [(mv, ov) for _, mv, ov in mets[key] if mv is not None and ov is not None]
            if not rows:
                continue
            mm, ms, _ = mean_sd([r[0] for r in rows])
            om, os_, _ = mean_sd([r[1] for r in rows])
            d = [ov - mv for mv, ov in rows]
            dm, dsd, ci, p, nn = paired_stats(d)
            nd = 0 if key in ('seq_params', 'bridge_params', 's1_best_ep', 's1_episodes',
                              'peak_train_mb', 'bench_peak_mb') else (3 if key == 'sec_per_ep' else 2)
            wins = (f'{sum(1 for x in d if x * better > 0)}/{nn}' if better else '')
            L.append(f'| {label} | {fmt(mm, nd)} ± {fmt(ms, nd)} | {fmt(om, nd)} ± {fmt(os_, nd)} '
                     f'| {fmt(dm, nd)} ± {fmt(dsd, nd)} | {"±" + fmt(ci, nd) if ci is not None else "—"} '
                     f'| {wins} | {fmt(p, 3) if p is not None else "—"} |')

        L += ['', f'### {t} [{adv}]: per seed ({REF} / {lab} / Δ)', '',
              '| seed | ' + ' | '.join(lbl for k, lbl, _ in METRICS if k in HEADLINE) + ' |',
              '|---|' + '---|' * len(HEADLINE)]
        seeds = sorted({si for rows in mets.values() for si, _, _ in rows}, key=_sk)
        for si in seeds:
            cells = []
            for key, _, _ in METRICS:
                if key not in HEADLINE:
                    continue
                mv, ov = next(((mv, ov) for s, mv, ov in mets[key] if s == si), (None, None))
                nd = 3 if key == 'sec_per_ep' else 2
                dd = fmt(ov - mv, nd) if (mv is not None and ov is not None) else '—'
                cells.append(f'{fmt(mv, nd)} / {fmt(ov, nd)} / {dd}')
            L.append(f'| {si[0]} ({si[1]}) | ' + ' | '.join(cells) + ' |')

    L += ['', '## Notes for the write-up', '',
          '- WMCA = frozen Stage 1 artifact (netC_R + source→target permutation); CGR = after '
          'Contrastive Graph Refinement (K-Means + Hungarian). Different decoders, both report '
          'clustering accuracy under a one-to-one class assignment.',
          '- "S1 selected IR_acc" is the checkpoint-selection score (an argmax over evaluations, '
          'optimistically biased); "S1 best-ckpt R" is that checkpoint re-evaluated on R.',
          '- s/episode includes the evaluation every TEST_EVERY episodes; the bridge benchmark '
          'isolates proj + the sequence stage(s) on a fixed batch (NUM_PER_CLASS × IR classes).',
          '- With n paired seeds the smallest attainable two-sided Wilcoxon p is 2/2^n '
          '(0.002 for n = 10, 0.0625 for n = 5).']
    report = '\n'.join(L) + '\n'
    with open(os.path.join(a.out, 'backbone_comparison.md'), 'w') as f:
        f.write(report)
    print(report)
    print(f'written to {os.path.abspath(a.out)}: backbone_comparison.md, backbone_pairs.csv, '
          f'backbone_runs_long.csv, backbone_curves.csv')
    return 0


if __name__ == '__main__':
    sys.exit(main())
