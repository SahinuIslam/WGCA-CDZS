
import json
import math
import os

import numpy as np

# Colour of class k (1-based); row 0 = background. Rows 1-18 are exactly the
# colours the upstream save_png used (Trubetskoy's distinct-colour set), so new
# maps stay comparable with every map made before. Rows 19-22 extend it to
# HongHu's 22 classes.
PALETTE = np.array([
    [0, 0, 0],                                                    # 0 background
    [230, 25, 75], [60, 180, 75], [255, 255, 25], [67, 99, 216],    # 1-4
    [245, 130, 49], [145, 30, 180], [66, 212, 244], [240, 50, 230],  # 5-8
    [191, 239, 69], [250, 190, 212], [70, 153, 144], [220, 190, 255],  # 9-12
    [154, 99, 36], [255, 250, 200], [128, 0, 0], [170, 255, 195],    # 13-16
    [128, 128, 0], [255, 255, 255],                                # 17-18
    [255, 216, 177], [0, 0, 117], [169, 169, 169], [47, 79, 79],     # 19-22
], dtype=np.uint8)

# Ground-truth class names, 1-based order as in each dataset's GT .mat.
CLASS_NAMES = {
    'SA': ['Brocoli green weeds 1', 'Brocoli green weeds 2', 'Fallow',
           'Fallow rough plow', 'Fallow smooth', 'Stubble', 'Celery',
           'Grapes untrained', 'Soil vineyard develop',
           'Corn senesced green weeds', 'Lettuce romaine 4wk',
           'Lettuce romaine 5wk', 'Lettuce romaine 6wk', 'Lettuce romaine 7wk',
           'Vineyard untrained', 'Vineyard vertical trellis'],
    'IP': ['Alfalfa', 'Corn-notill', 'Corn-mintill', 'Corn', 'Grass-pasture',
           'Grass-trees', 'Grass-pasture-mowed', 'Hay-windrowed', 'Oats',
           'Soybean-notill', 'Soybean-mintill', 'Soybean-clean', 'Wheat',
           'Woods', 'Buildings-Grass-Trees-Drives', 'Stone-Steel-Towers'],
    'Houston': ['Healthy grass', 'Stressed grass', 'Synthetic grass', 'Trees',
                'Soil', 'Water', 'Residential', 'Commercial', 'Road',
                'Highway', 'Railway', 'Parking lot 1', 'Parking lot 2',
                'Tennis court', 'Running track'],
    'KSC': ['Scrub', 'Willow swamp', 'Cabbage palm hammock',
            'Cabbage palm/oak hammock', 'Slash pine', 'Oak/broadleaf hammock',
            'Hardwood swamp', 'Graminoid marsh', 'Spartina marsh',
            'Cattail marsh', 'Salt marsh', 'Mud flats', 'Water'],
    'LongKou': ['Corn', 'Cotton', 'Sesame', 'Broad-leaf soybean',
                'Narrow-leaf soybean', 'Rice', 'Water', 'Roads and houses',
                'Mixed weed'],
    'HanChuan': ['Strawberry', 'Cowpea', 'Soybean', 'Sorghum', 'Water spinach',
                 'Watermelon', 'Greens', 'Trees', 'Grass', 'Red roof',
                 'Gray roof', 'Plastic', 'Bare soil', 'Road', 'Bright object',
                 'Water'],
    'HongHu': ['Red roof', 'Road', 'Bare soil', 'Cotton', 'Cotton firewood',
               'Rape', 'Chinese cabbage', 'Pakchoi', 'Cabbage', 'Tuber mustard',
               'Brassica parachinensis', 'Brassica chinensis',
               'Small Brassica chinensis', 'Lactuca sativa', 'Celtuce',
               'Film covered lettuce', 'Romaine lettuce', 'Carrot',
               'White radish', 'Garlic sprout', 'Broad bean', 'Tree'],
}

MAP_KINDS = ('GT', 'IR', 'R', 'ALL')


def class_names(target, n_classes):
    names = CLASS_NAMES.get(target)
    if names is None or len(names) != n_classes:
        return [f'Class {k}' for k in range(1, n_classes + 1)]
    return list(names)


# ---------------------------------------------------------------------------
# 1. place the predictions and prove the placement
# ---------------------------------------------------------------------------
def build_maps(G, Row, Column, RandPerm, n_train, n_test_ir,
               ir_pred, r_pred, ir_labels, r_labels, half_width,
               ir_classes=None, r_classes=None, gt_unpadded=None):

    gt = np.asarray(G).astype(np.int64)
    Row, Column = np.asarray(Row), np.asarray(Column)
    perm = np.asarray(RandPerm).astype(np.int64).ravel()
    n_train, n_test_ir = int(n_train), int(n_test_ir)
    n_test_r = len(perm) - n_train - n_test_ir
    ir_pred = np.asarray(ir_pred).astype(np.int64).ravel()
    r_pred = np.asarray(r_pred).astype(np.int64).ravel()
    ir_labels = np.asarray(ir_labels).astype(np.int64).ravel()
    r_labels = np.asarray(r_labels).astype(np.int64).ravel()

    if not (len(ir_pred) == len(ir_labels) == n_test_ir):
        raise AssertionError(f'IR: {len(ir_pred)} predictions, {len(ir_labels)} labels, '
                             f'{n_test_ir} IR test pixels in RandPerm')
    if not (len(r_pred) == len(r_labels) == n_test_r):
        raise AssertionError(f'R: {len(r_pred)} predictions, {len(r_labels)} labels, '
                             f'{n_test_r} R pixels in RandPerm')

    def pixels(lo, hi):
        k = perm[lo:hi]
        return Row[k], Column[k]

    tr = pixels(0, n_train)
    ir = pixels(n_train, n_train + n_test_ir)
    rr = pixels(n_train + n_test_ir, len(perm))

    # Alignment proof: the pixel each prediction is painted on must carry the
    # very label that prediction was scored against.
    for name, (pr, pc), lab in (('IR', ir, ir_labels), ('R', rr, r_labels)):
        bad = np.flatnonzero(gt[pr, pc] - 1 != lab)
        if bad.size:
            raise AssertionError(
                f'{name} map misaligned: {bad.size}/{lab.size} predictions would be '
                f'painted on a pixel whose ground truth is not the label they were '
                f'scored against (first at prediction {bad[0]}). The loader order no '
                f'longer follows RandPerm -- do not use these maps.')

    # Every labelled pixel exactly once.
    cover = np.zeros_like(gt)
    for pr, pc in (tr, ir, rr):
        np.add.at(cover, (pr, pc), 1)
    if not np.array_equal(cover, (gt > 0).astype(np.int64)):
        raise AssertionError(f'pixel coverage wrong: {int((cover > 1).sum())} painted '
                             f'twice, {int(((gt > 0) & (cover == 0)).sum())} labelled '
                             f'pixels never painted')

    for name, pred, allowed in (('IR', ir_pred, ir_classes), ('R', r_pred, r_classes)):
        if allowed is not None:
            extra = sorted(set(pred.tolist()) - {int(c) for c in allowed})
            if extra:
                raise AssertionError(f'{name} predictions contain classes {extra} '
                                     f'outside the {name} class list {sorted(allowed)}')
        if pred.size and pred.min() < 0:
            raise AssertionError(f'{name} predictions contain negative class ids')

    ir_map = np.zeros_like(gt)
    r_map = np.zeros_like(gt)
    all_map = np.zeros_like(gt)
    # The few-shot labelled IR pixels (5 per IR class) are training pixels: no
    # prediction exists for them, so the IR and ALL maps show them at their
    # label (as the upstream ALL map did); left black they look like holes.
    # Every other painted pixel is a prediction, and OA below is computed on
    # the test pixels only.
    ir_map[tr] = gt[tr]
    ir_map[ir] = ir_pred + 1
    r_map[rr] = r_pred + 1
    all_map[tr] = gt[tr]
    all_map[ir] = ir_pred + 1
    all_map[rr] = r_pred + 1
    test_ir = np.zeros(gt.shape, dtype=bool)
    test_r = np.zeros(gt.shape, dtype=bool)
    test_ir[ir] = True
    test_r[rr] = True

    hw = int(half_width)
    inner = np.zeros(gt.shape, dtype=bool)
    inner[hw:gt.shape[0] - hw, hw:gt.shape[1] - hw] = True
    if (gt[~inner] != 0).any() or (all_map[~inner] != 0).any():
        raise AssertionError(f'labelled pixels inside the {hw}-px padding border -- '
                             f'cropping would drop them')

    def crop(m):
        return m[hw:m.shape[0] - hw, hw:m.shape[1] - hw]

    maps = {'GT': crop(gt), 'IR': crop(ir_map), 'R': crop(r_map), 'ALL': crop(all_map)}
    if gt_unpadded is not None:
        g0 = np.asarray(gt_unpadded).astype(np.int64)
        if g0.shape != maps['GT'].shape or not np.array_equal(g0, maps['GT']):
            raise AssertionError(f'cropped G {maps["GT"].shape} differs from the loaded '
                                 f'ground truth {g0.shape}')

    g = maps['GT']
    m_ir, m_r = crop(test_ir), crop(test_r)
    stats = dict(
        shape=list(g.shape), half_width=hw,
        n_train=n_train, n_ir=int(m_ir.sum()), n_r=int(m_r.sum()),
        IR_OA=100.0 * float(np.mean(maps['IR'][m_ir] == g[m_ir])) if m_ir.any() else float('nan'),
        R_OA=100.0 * float(np.mean(maps['R'][m_r] == g[m_r])) if m_r.any() else float('nan'),
        ALL_OA=100.0 * float(np.mean(maps['ALL'][m_ir | m_r] == g[m_ir | m_r])),
        R_counts={int(k): int(v) for k, v in zip(*np.unique(maps['R'][m_r], return_counts=True))},
    )
    return maps, stats


def check_scores(stats, reported, tol=1e-6):
    """OA from the painted maps vs the OA the run printed (both in %)."""
    bad = {k: (stats[k], float(v)) for k, v in reported.items()
           if v is not None and abs(stats[k] - float(v)) > tol}
    if bad:
        raise AssertionError('OA from the maps differs from the reported OA: ' +
                             ', '.join(f'{k} map {a:.4f} vs reported {b:.4f}'
                                       for k, (a, b) in bad.items()))


# ---------------------------------------------------------------------------
# 2. draw
# ---------------------------------------------------------------------------
def colourise(label_map):
    m = np.asarray(label_map).astype(np.int64)
    if m.min() < 0 or m.max() >= len(PALETTE):
        raise ValueError(f'class id {int(m.max())} has no colour (palette holds '
                         f'1..{len(PALETTE) - 1}); extend classmap.PALETTE')
    return PALETTE[m]


def _upscale(rgb, min_long_side=2000):
    """Nearest-neighbour upscale by an integer factor. PDF viewers that smooth
    small embedded images then still show sharp class boundaries."""
    s = max(1, math.ceil(min_long_side / max(rgb.shape[:2])))
    return np.repeat(np.repeat(rgb, s, axis=0), s, axis=1)


def _pdf_rc():
    import matplotlib
    # TrueType text (editable, accepted by IEEE PDF eXpress). DejaVu Sans ships
    # with matplotlib, so every machine embeds the same TrueType font.
    return matplotlib.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42,
                                  'font.family': 'DejaVu Sans',
                                  'font.size': 8, 'text.color': '#222222'})


def save_map_pdf(label_map, path, dpi=300):
    """One map, edge to edge, no axes or margins -- for \\includegraphics."""
    from matplotlib.figure import Figure
    rgb = _upscale(colourise(label_map))
    h, w = rgb.shape[:2]
    with _pdf_rc():
        fig = Figure(figsize=(w / dpi, h / dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        # interpolation='none': the PDF embeds this array as it is (lossless
        # Flate), with no resampling by matplotlib
        ax.imshow(rgb, interpolation='none')
        fig.savefig(path, dpi=dpi)
    return path


def save_overview_pdf(maps, path, target, title, stats, ir_classes, r_classes,
                      n_classes):
    """GT | IR | R | ALL side by side, with a legend naming every class."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    H, W = maps['GT'].shape
    aspect = W / H
    nr, nc = (1, 4) if aspect <= 1.3 else ((2, 2) if aspect < 2.0 else (4, 1))

    names = class_names(target, n_classes)
    r_set = {int(c) for c in (r_classes or [])}
    present = sorted(int(k) for k in np.unique(maps['GT']) if k > 0)
    handles = [Patch(facecolor=PALETTE[k] / 255.0, edgecolor='#9a9a9a', linewidth=0.4)
               for k in present]
    labels = [f'{k} {names[k - 1]}' + ('  (R)' if (k - 1) in r_set else '')
              for k in present]

    fig_w, margin, gap, head, sup = 7.16, 0.10, 0.10, 0.24, 0.52
    leg_cols = 4 if fig_w >= 6 else 2
    leg_h = 0.16 * math.ceil(len(labels) / leg_cols) + 0.30
    pw = (fig_w - 2 * margin - (nc - 1) * gap) / nc
    ph = pw * H / W
    fig_h = sup + nr * (head + ph) + (nr - 1) * gap + leg_h + margin

    panels = [('GT', 'Ground truth'),
              ('IR', f"IR prediction  OA {stats['IR_OA']:.2f}%"),
              ('R', f"R prediction  OA {stats['R_OA']:.2f}%"),
              ('ALL', f"All tasks  OA {stats['ALL_OA']:.2f}%")]
    with _pdf_rc():
        fig = Figure(figsize=(fig_w, fig_h))
        fig.text(margin / fig_w, 1 - 0.14 / fig_h, title, ha='left', va='top',
                 fontsize=9.5, fontweight='bold', color='#222222')
        fig.text(margin / fig_w, 1 - 0.31 / fig_h,
                 'Black = unlabelled / not part of that task.   (R) = zero-shot '
                 '(relevant-task) class.\nIR and ALL show the few-shot labelled '
                 f"pixels ({stats['n_train']}) at their label; OA is over test pixels.",
                 ha='left', va='top', fontsize=6.5, color='#555555')
        for i, (kind, ttl) in enumerate(panels):
            r_i, c_i = divmod(i, nc)
            x0 = margin + c_i * (pw + gap)
            y_top = fig_h - sup - r_i * (head + ph + gap)
            ax = fig.add_axes([x0 / fig_w, (y_top - head - ph) / fig_h,
                               pw / fig_w, ph / fig_h])
            ax.imshow(_upscale(colourise(maps[kind])), interpolation='none')
            ax.set_axis_off()
            fig.text((x0 + pw / 2) / fig_w, (y_top - 0.05) / fig_h, ttl,
                     ha='center', va='top', fontsize=7.5, color='#222222')
        fig.legend(handles, labels, loc='lower left', ncol=leg_cols,
                   bbox_to_anchor=(margin / fig_w, margin / fig_h * 0.5),
                   frameon=False, fontsize=6.5, handlelength=1.1,
                   handleheight=0.9, columnspacing=1.0, labelspacing=0.35,
                   borderaxespad=0.0)
        fig.savefig(path)
    return path


# ---------------------------------------------------------------------------
# 3. write everything for one run
# ---------------------------------------------------------------------------
def write_maps(out_dir, stem, maps, stats, meta):
    """{stem}_{GT,IR,R,ALL}.pdf, {stem}_overview.pdf and {stem}_maps.npz."""
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, f'{stem}_maps.npz'),
                        meta=np.array(json.dumps(dict(meta, stats=stats))),
                        **{k: maps[k].astype(np.uint8) for k in MAP_KINDS})
    return draw_all(out_dir, stem, maps, stats, meta)


def draw_all(out_dir, stem, maps, stats, meta):
    paths = [save_map_pdf(maps[k], os.path.join(out_dir, f'{stem}_{k}.pdf'))
             for k in MAP_KINDS]
    title = (f"{meta['target']}  seed index {meta['seed_index']} (seed {meta['seed']})  "
             f"{meta.get('run_label', '')}  {meta.get('arm', '')}").strip()
    paths.append(save_overview_pdf(
        maps, os.path.join(out_dir, f'{stem}_overview.pdf'), meta['target'], title,
        stats, meta.get('ir_classes'), meta.get('r_classes'), meta['n_classes']))
    return paths


def redraw(npz_path, out_dir=None):
    z = np.load(npz_path)
    meta = json.loads(str(z['meta']))
    maps = {k: z[k].astype(np.int64) for k in MAP_KINDS}
    stem = os.path.basename(npz_path)[:-len('_maps.npz')]
    return draw_all(out_dir or os.path.dirname(npz_path), stem, maps, meta['stats'], meta)


# ---------------------------------------------------------------------------
# synthetic self-test (preflight 4d)
# ---------------------------------------------------------------------------
def selftest(out_dir=None, verbose=True):
    """Builds a padded toy scene with the SAME index logic as
    get_train_test_loader(), then checks: placement, crop, OA, and that a
    reordered prediction vector is refused."""
    import tempfile
    rng = np.random.RandomState(0)
    hw, H, W, n_cls = 4, 40, 24, 6
    gt0 = np.zeros((H, W), dtype=np.int64)
    for k in range(n_cls):                           # 6 horizontal bands
        gt0[3 + 6 * k: 8 + 6 * k, 2:W - 2] = k + 1
    G = np.zeros((H + 2 * hw, W + 2 * hw), dtype=np.int64)
    G[hw:hw + H, hw:hw + W] = gt0
    Row, Column = np.nonzero(G)
    ir_cls, r_cls = [0, 2, 3, 5], [1, 4]
    train, t_ir, t_r = [], [], []
    for i in range(n_cls):
        idx = [j for j in range(len(Row)) if G[Row[j], Column[j]] == i + 1]
        rng.shuffle(idx)
        if i in ir_cls:
            train += idx[:2]
            t_ir += idx[2:]
        else:
            t_r += idx
    rng.shuffle(t_ir)
    rng.shuffle(t_r)
    perm = np.array(train + t_ir + t_r)
    ir_lab = G[Row[perm[len(train):len(train) + len(t_ir)]],
               Column[perm[len(train):len(train) + len(t_ir)]]] - 1
    r_lab = G[Row[perm[len(train) + len(t_ir):]], Column[perm[len(train) + len(t_ir):]]] - 1
    ir_pred = ir_lab.copy()
    ir_pred[:10] = 0                                  # some IR errors
    r_pred = r_lab.copy()
    r_pred[:7] = 4 if r_lab[0] == 1 else 1            # some R errors

    maps, st = build_maps(G, Row, Column, perm, len(train), len(t_ir), ir_pred, r_pred,
                          ir_lab, r_lab, hw, ir_cls, r_cls, gt_unpadded=gt0)
    assert maps['GT'].shape == (H, W), maps['GT'].shape
    want_ir = 100 * np.mean(ir_pred == ir_lab)
    want_r = 100 * np.mean(r_pred == r_lab)
    want_all = 100 * np.mean(np.r_[ir_pred, r_pred] == np.r_[ir_lab, r_lab])
    check_scores(st, dict(IR_OA=want_ir, R_OA=want_r, ALL_OA=want_all))
    assert (maps['IR'] > 0).sum() == len(t_ir) + len(train) and (maps['R'] > 0).sum() == len(t_r)
    assert st['n_ir'] == len(t_ir) and st['n_r'] == len(t_r)
    assert np.array_equal(maps['ALL'] > 0, gt0 > 0)
    assert want_ir < 100 and not np.array_equal(maps['ALL'], gt0), \
        'ALL map equals GT although IR has errors -- the old bug'

    # a prediction vector in the wrong order must be refused
    try:
        build_maps(G, Row, Column, perm, len(train), len(t_ir), ir_pred[::-1],
                   r_pred, ir_lab[::-1], r_lab, hw)
        refused = False
    except AssertionError:
        refused = True
    assert refused, 'reordered IR labels were not detected'

    out = out_dir or tempfile.mkdtemp(prefix='classmap_selftest_')
    meta = dict(target='SA', seed_index=0, seed=0, run_label='selftest', arm='',
                ir_classes=ir_cls, r_classes=r_cls, n_classes=n_cls)
    paths = write_maps(out, 'selftest', maps, st, meta)
    for p in paths:
        with open(p, 'rb') as f:
            assert f.read(5) == b'%PDF-', p
    again = redraw(os.path.join(out, 'selftest_maps.npz'))
    assert len(again) == len(paths)
    if verbose:
        print(f'[selftest] placement, crop {H}x{W}, OA (IR {st["IR_OA"]:.2f} '
              f'R {st["R_OA"]:.2f} ALL {st["ALL_OA"]:.2f}), reorder refused, '
              f'{len(paths)} PDFs + npz redraw OK -> {out}')
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('npz', nargs='?', help='<stem>_maps.npz written by run_stage2.py')
    ap.add_argument('--out', help='output folder (default: next to the npz)')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        selftest(a.out)
    elif a.npz:
        for p in redraw(a.npz, a.out):
            print(p)
    else:
        ap.error('give an npz file or --selftest')
