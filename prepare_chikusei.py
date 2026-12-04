
import argparse
import os
import pickle
import sys
import time

import numpy as np
from sklearn import preprocessing

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG

PATCH = 4          # -> 9x9 patches
SEED  = 1334       # the author's sampling seed; keep for comparability


def _find_gt(mat, key, want_shape):
    """
    Pull the (H, W) label array out of the Chikusei ground-truth .mat.

    The standard release stores it inside a MATLAB struct, so mat['GT'] is a
    structured array rather than the labels. How deep it nests varies between
    copies, so rather than assuming a path we search the object graph for the
    one array whose shape matches the image -- unambiguous, since nothing else
    in the file is 2517x2335.
    """
    seen = []

    def walk(obj, depth=0):
        if depth > 8:
            return None
        arr = np.asarray(obj) if not isinstance(obj, np.ndarray) else obj
        if arr.dtype.names:                      # MATLAB struct
            for name in arr.dtype.names:
                got = walk(arr[name], depth + 1)
                if got is not None:
                    return got
            return None
        if arr.dtype == object:                  # cell array
            for item in arr.flat:
                got = walk(item, depth + 1)
                if got is not None:
                    return got
            return None
        seen.append(arr.shape)
        if arr.ndim == 2 and arr.shape == want_shape:
            return arr
        if arr.ndim == 2 and arr.shape == want_shape[::-1]:
            return arr.T
        return None

    root = mat[key] if key in mat else None
    if root is not None:
        found = walk(root)
        if found is not None:
            return found

    for k, v in mat.items():
        if k.startswith('__'):
            continue
        found = walk(v)
        if found is not None:
            print(f"      (ground truth found under '{k}')")
            return found

    raise ValueError(
        f"No {want_shape} array found in the ground-truth file. "
        f"Arrays seen: {sorted(set(seen))[:10]}")


def _load_cube(path, key, want_shape):
    """
    Load the Chikusei cube, whichever way the .mat is stored.

    MATLAB v7.3 files are HDF5, and HDF5 stores arrays in the REVERSE axis
    order from scipy.io / hdf5storage. The same file yields (2517,2335,128)
    through one reader and (128,2335,2517) through the other -- a full axis
    reversal, not just the band axis moving. Getting this wrong silently
    produces a cube with the spatial axes swapped, which still loads and still
    trains. So orient by matching the expected shape, not by assuming a reader.
    """
    H, W, C = want_shape
    cube = None

    try:
        import hdf5storage
        cube = hdf5storage.loadmat(path)[key]
        print(f"      read with hdf5storage: {cube.shape}")
    except Exception as e:
        print(f"      hdf5storage unavailable ({type(e).__name__}), trying scipy")
        try:
            import scipy.io as sio
            cube = sio.loadmat(path)[key]
            print(f"      read with scipy: {cube.shape}")
        except Exception as e2:
            print(f"      scipy failed ({type(e2).__name__}), trying h5py")
            import h5py
            with h5py.File(path, 'r') as f:
                if key not in f:
                    raise KeyError(f"'{key}' not in {path}. Available: {list(f.keys())}")
                cube = np.array(f[key])
            print(f"      read with h5py: {cube.shape}")

    if cube.shape == want_shape:
        return cube

    import itertools
    for perm in itertools.permutations(range(3)):
        if tuple(np.array(cube.shape)[list(perm)]) == want_shape:
            print(f"      reorienting {cube.shape} -> {want_shape} via {perm}")
            return np.transpose(cube, perm)

    raise ValueError(
        f"cube is {cube.shape}; no permutation gives {want_shape}. "
        f"Check config.CHIKUSEI['shape'] against the actual file.")


def load_chikusei():
    d = CFG.chikusei()
    print(f"[1/5] loading {d['data_path']}")
    cube = _load_cube(d['data_path'], d['data_key'], d['shape'])
    print(f"      cube {cube.shape} {cube.dtype}")

    print(f"      loading ground truth {os.path.basename(d['label_path'])}")
    try:
        import scipy.io as sio
        lab = sio.loadmat(d['label_path'])
    except NotImplementedError:
        import h5py
        with h5py.File(d['label_path'], 'r') as f:
            lab = {k: np.array(f[k]) for k in f.keys()}

    gt = _find_gt(lab, d['label_key'], d['shape'][:2])
    print(f"      gt {gt.shape}, {len(np.unique(gt)) - 1} classes")
    return cube, gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()

    out = CFG.CHIKUSEI_IMDB
    if os.path.exists(out) and not a.force:
        gb = os.path.getsize(out) / 2**30
        print(f"Already built: {out} ({gb:.2f} GB). Use --force to rebuild.")
        return

    t0 = time.time()
    cube, gt = load_chikusei()
    H, W, C = cube.shape

    print("[2/5] per-band standardisation")
    flat = cube.reshape(-1, C)
    del cube
    flat = preprocessing.scale(flat).astype(np.float32)
    cube = flat.reshape(H, W, C)
    del flat

    print(f"[3/5] zero-padding by {PATCH}")
    padded = np.pad(cube, ((PATCH, PATCH), (PATCH, PATCH), (0, 0)),
                    mode='constant', constant_values=0)
    del cube

    print("[4/5] sampling labelled pixels")
    gt_flat = gt.reshape(-1)
    np.random.seed(SEED)
    idx = np.where(gt_flat > 0)[0]
    np.random.shuffle(idx)
    n = len(idx)
    print(f"      {n} labelled pixels across {int(gt_flat.max())} classes")

    rows = idx // W + PATCH
    cols = idx % W + PATCH
    y = gt_flat[idx].astype(np.int64) - 1        # 1-based -> 0-based

    print(f"[5/5] extracting {n} patches of 9x9x{C}  "
          f"(~{n * 81 * C * 4 / 2**30:.2f} GB)")
    side = 2 * PATCH + 1
    data = np.empty((n, side, side, C), dtype=np.float32)
    step = max(1, n // 20)
    for i, (r, c) in enumerate(zip(rows, cols)):
        data[i] = padded[r - PATCH:r + PATCH + 1, c - PATCH:c + PATCH + 1, :]
        if i % step == 0:
            print(f"      {i}/{n}  ({100 * i / n:.0f}%)", flush=True)
    del padded

    imdb = {'data': data, 'Labels': y, 'set': np.ones(n, dtype=np.int64)}

    # Write to .tmp then rename: an interrupted write cannot leave a file that
    # looks complete but is truncated.
    tmp = out + '.tmp'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print(f"      writing {tmp}")
    with open(tmp, 'wb') as f:
        pickle.dump(imdb, f, protocol=4)
    os.replace(tmp, out)

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min")
    print(f"  {out}  ({os.path.getsize(out) / 2**30:.2f} GB)")
    print(f"  data {imdb['data'].shape}, labels {imdb['Labels'].shape}, "
          f"{len(np.unique(y))} classes")


if __name__ == '__main__':
    main()
