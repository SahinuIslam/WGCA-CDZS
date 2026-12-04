
import torch
import torch.nn as nn
import cv2
import torch.nn.functional as F
from torch.autograd import Variable
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import Sampler
import numpy as np
import os
import math
import argparse
import scipy as sp
import scipy.stats
import pickle
import random
import scipy.io as sio
from sklearn.decomposition import PCA
from sklearn import metrics
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.io import savemat
from sklearn import preprocessing
from sklearn.neighbors import KNeighborsClassifier
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import style
from matplotlib.colors import ListedColormap

import torch as _torch
# TF32 must be enabled in THIS process. Setting it in a notebook cell does
# nothing here -- `!python run_stage1.py` is a separate interpreter.
# A100 fp32 peak is 19.5 TFLOPS; with TF32 it is 156. The frozen encoder is
# inference-only, so the reduced mantissa is not a correctness concern.
_torch.backends.cuda.matmul.allow_tf32 = True
_torch.backends.cudnn.allow_tf32 = True
_torch.set_float32_matmul_precision('high')

import config as CFG
import split_rules
import ckpt as ckptmod
from model.wgca_cdzs import ZSDAModel
import runlog
# Filled by get_train_test_loader: was the R-pixel cache rebuilt this run,
# and the hash of what it holds. Goes into the run record.
_CACHE_STATE = {}

import time
import json
import self_utils
from torch.utils.tensorboard import SummaryWriter
# import models
# np.random.seed(1337)
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
torch.cuda.set_device(0)  # FIX B2
# gpuid = 0
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'

Target_name = CFG.TARGET
checkpoints_path = CFG.checkpoints_path(Target_name)
os.makedirs(CFG.LOG_ROOT, exist_ok=True)
os.makedirs(CFG.RESULT_ROOT, exist_ok=True)
log_path = './log/GCC/'+Target_name


# Select_Method = 'Seq'
Select_Method = 'Rod'

# ===== dataset properties come from config.py =============================
# The upstream if/elif chain hardcoded class counts and paths per dataset and
# only covered UP/Ut/MS/PC/SA/IP/Ho. config.DATASETS is now the single source,
# and it also carries the two things load_data2 cannot infer:
#   data_key / label_key -- the .mat variable name. KSC stores its cube under
#     'data', not 'KSC_data', so filename-derived keys fail for it.
#   axis -- 'chw' for KSC, which ships band-first; load_data2 transposes it
#     before standardising.
_ds        = CFG.dataset(Target_name)
class_num  = _ds['classes']
IR_task    = _ds['ir_task']
R_task     = _ds['r_task']
test_data  = _ds['data_path']
test_label = _ds['label_path']
print(f"[cfg] {Target_name}: {_ds['sensor']}, {_ds['channels']} bands, "
      f"{class_num} classes (IR {IR_task} / R {R_task}), "
      f"split={_ds['split_source']}")

# Constrained-split rule table for this target (Rules 1-4), or None if the
# target has no SPLIT_RULES entry -- in which case every call below degrades
# to the unconstrained upstream behaviour and IP results stay reproducible.
_SPLIT_RULES = split_rules.rules_for(Target_name)
if _SPLIT_RULES is None:
    print(f'[split] {Target_name}: no SPLIT_RULES entry -- unconstrained draw')
else:
    print(f"[split] {Target_name}: "
          f"{len(_SPLIT_RULES['families'])} groups "
          + ", ".join(f"{f['name']} {split_rules._bound_text(f)}"
                      for f in _SPLIT_RULES['families'])
          + f" in R; R floor {_SPLIT_RULES['min_r_samples']} px, "
          f"forced-IR {sorted(c + 1 for c in _SPLIT_RULES['force_ir'])}")

###############################################################################
parser = argparse.ArgumentParser(description="Few Shot Visual Recognition")
parser.add_argument("-f","--feature_dim", type=int, default=160)
parser.add_argument("-c","--src_input_dim", type=int, default=128)
parser.add_argument("-d","--tar_input_dim", type=int, default=103)  # PaviaU=103；salinas=204
parser.add_argument("-n","--n_dim",type = int, default=64)
parser.add_argument("-w","--class_num",type = int, default=class_num)  #UP class
parser.add_argument("-s","--shot_num_per_class", type=int, default = 1)
parser.add_argument("-b","--query_num_per_class", type=int, default = 19)
parser.add_argument("-e","--episode", type=int, default=20000)
parser.add_argument("-t","--test_episode", type=int, default=600)
parser.add_argument("-l","--learning_rate", type=float, default=0.0005)  #0.0005 0.001
# parser.add_argument("-g","--gpu",type=int, default=1)
parser.add_argument("-u","--hidden_unit", type=int, default=10)
# target
parser.add_argument("-m","--test_class_num", type=int, default=class_num)
parser.add_argument("-z","--test_lsample_num_per_class", type=int, default=5, help='5 4 3 2 1')

args = parser.parse_args(args=[])

# Hyper Parameters
Batch_size = 64
PATCHSIZE_half = 4
FEATURE_DIM = args.feature_dim
SRC_INPUT_DIMENSION = args.src_input_dim
TAR_INPUT_DIMENSION = args.tar_input_dim
N_DIMENSION = args.n_dim
CLASS_NUM = args.class_num
SHOT_NUM_PER_CLASS = args.shot_num_per_class
QUERY_NUM_PER_CLASS = args.query_num_per_class
EPISODE = args.episode
TEST_EPISODE = args.test_episode
LEARNING_RATE = args.learning_rate
# GPU = args.gpu
HIDDEN_UNIT = args.hidden_unit

TEST_CLASS_NUM = args.test_class_num  # the number of class
TEST_LSAMPLE_NUM_PER_CLASS = args.test_lsample_num_per_class  # the number of labeled samples per class 5 4 3 2 1

self_utils.same_seeds(0)
res_name = './result/' + Target_name + "_ZSDA_"

if not os.path.exists(log_path):
    os.makedirs(log_path)
writer = SummaryWriter(log_path)

# checkpoints_path = '1009_checkpoints_pre-train'
if not os.path.exists(checkpoints_path):
    os.makedirs(checkpoints_path)

classificationMap_path = 'result'
if not os.path.exists(classificationMap_path):
    os.makedirs(classificationMap_path)


# load source domain data set
with open(CFG.CHIKUSEI_IMDB, 'rb') as handle:
    source_imdb = pickle.load(handle)
print(source_imdb.keys())
print(source_imdb['Labels'])

# process source domain data set
data_train = source_imdb['data']  # (77592, 9, 9, 128)
labels_train = source_imdb['Labels']  # 77592
# patchlab_train = source_imdb['patch_label']
print(data_train.shape)
print(labels_train.shape)
# print(patchlab_train.shape)
keys_all_train = sorted(list(set(labels_train)))  # class [0,...,18]
print(keys_all_train)  # [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
label_encoder_train = {}  
for i in range(len(keys_all_train)):
    label_encoder_train[keys_all_train[i]] = i
print(label_encoder_train)

train_set = {}
for class_, path in zip(labels_train, data_train):
    if label_encoder_train[class_] not in train_set:
        train_set[label_encoder_train[class_]] = []
    train_set[label_encoder_train[class_]].append(path)
print(train_set.keys())
data = train_set
del train_set
del keys_all_train
del label_encoder_train

print("Num classes for source domain datasets: " + str(len(data)))
print(data.keys())
data = self_utils.sanity_check(data)  # 200 labels samples per class,class 18 only have 145 samples, which has been delete
print("Num classes of the number of class larger than 200: " + str(len(data)))

for class_ in data:
    for i in range(len(data[class_])):
        image_transpose = np.transpose(data[class_][i], (2, 0, 1))  # （9,9,128）-> (128,9,9)
        data[class_][i] = image_transpose

# source few-shot classification data
metatrain_data = data  # 18 classes, 200samples/class
print(len(metatrain_data.keys()), metatrain_data.keys())
del data

# source domain adaptation data
print(source_imdb['data'].shape)  # (77592, 9, 9, 128)
source_imdb['data'] = source_imdb['data'].transpose((1, 2, 3, 0))  #(9, 9, 100, 77592)
print(source_imdb['data'].shape)  #(9, 9, 100, 77592)
print(source_imdb['Labels'].shape)
source_dataset = self_utils.matcifar(source_imdb, train=1, d=3, medicinal=0)
source_loader = torch.utils.data.DataLoader(source_dataset, batch_size=Batch_size, shuffle=True, num_workers=0, drop_last=True)
del source_dataset, source_imdb
N_Train, N_Test_r, N_Test_ir = 0, 0, 0


# KSC ships as (C, H, W); every other dataset is (H, W, C). load_data2
# transposes to (H, W, C) BEFORE its per-band standardisation (transposing
# afterwards, as this file used to, standardised image columns instead of
# bands), so nothing downstream has to care which dataset it is looking at.
Data_Band_Scaler, GroundTruth = self_utils.load_data2(
    test_data, test_label,
    datakey=_ds['data_key'], labelkey=_ds['label_key'], axis=_ds['axis'])
if Data_Band_Scaler.shape[-1] != _ds['channels']:
    raise ValueError(
        f"{Target_name}: loaded {Data_Band_Scaler.shape[-1]} bands, config says "
        f"{_ds['channels']}. Check data_key/axis in config.DATASETS.")
if len(CFG.target_wavelengths(Target_name)) != _ds['channels']:
    raise ValueError(
        f"{Target_name}: {len(CFG.target_wavelengths(Target_name))} wavelengths "
        f"vs {_ds['channels']} bands. These must match exactly.")
print(f"[wave] real calibrated band centres only -- "
      f"source {len(CFG.source_wavelengths())} bands "
      f"{CFG.source_wavelengths().min():.2f}-{CFG.source_wavelengths().max():.2f} nm, "
      f"target {len(CFG.target_wavelengths(Target_name))} bands "
      f"{CFG.target_wavelengths(Target_name).min():.2f}-"
      f"{CFG.target_wavelengths(Target_name).max():.2f} nm")
Taeget_alignment_set = {}

# ===========================================================================
# PADDED TARGET SCENE -- built ONCE, outside the seed loop
# ===========================================================================
# Reproduces exactly what get_train_test_loader() computes internally as its
# local `data`: flip(Data_Band_Scaler) sliced by HalfWidth. Every target test
# patch is a 9x9 window of THIS array, addressed by the same Row/Column that
# np.nonzero(G) produces inside that function.
#
# It is seed-invariant: flip() and the slice depend only on Data_Band_Scaler,
# which is module-level and fixed. The seed decides which pixels land in the
# IR/R split, never what the pixels are. So the HyperSL encoding of this scene
# is computed once for the whole session and reused by all 10 seeds --
# 23,409 spectra in total, against 826,119 per test() call before.
_HALF = PATCHSIZE_half
_nRow_t, _nCol_t, _ = Data_Band_Scaler.shape
_PADDED_SCENE = self_utils.flip(Data_Band_Scaler)[
    _nRow_t - _HALF: 2 * _nRow_t + _HALF,
    _nCol_t - _HALF: 2 * _nCol_t + _HALF, :]
print(f'[scene] padded target scene {_PADDED_SCENE.shape} '
      f'({_PADDED_SCENE.shape[0] * _PADDED_SCENE.shape[1]} px), seed-invariant')

# Encoded on the first seed, reused by every later one.
_SCENE_EMB = None


# get train_loader and test_loader
def get_train_test_loader(Data_Band_Scaler, GroundTruth, class_num, shot_num_per_class):
    print(Data_Band_Scaler.shape)  # (610, 340, 103)
    [nRow, nColumn, nBand] = Data_Band_Scaler.shape

    '''label start'''
    num_class = int(np.max(GroundTruth))
    data_band_scaler = self_utils.flip(Data_Band_Scaler)
    groundtruth = self_utils.flip(GroundTruth)
    del Data_Band_Scaler
    del GroundTruth

    HalfWidth = PATCHSIZE_half  # 4 patchsize
    G = groundtruth[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth]
    data = data_band_scaler[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth,:]

    [Row, Column] = np.nonzero(G)  # (10249,) (10249,)
    # print(Row)
    del data_band_scaler
    del groundtruth

    nSample = np.size(Row)
    print('number of sample', nSample)

    # Sampling samples
    train = {}
    test = {}
    test_r = {}
    test_ir = {}
    da_train = {}  # Data Augmentation
    m = int(np.max(G))  # 9
    nlabeled = TEST_LSAMPLE_NUM_PER_CLASS   # 5
    print('labeled number per class:', nlabeled)
    print((200 - nlabeled) / nlabeled + 1)
    print(math.ceil((200 - nlabeled) / nlabeled) + 1)

    for i in range(m):
        indices = [j for j, x in enumerate(Row.ravel().tolist()) if G[Row[j], Column[j]] == i + 1]
        np.random.shuffle(indices)
        nb_val = shot_num_per_class

        
        if i in IR_class_list:
            train[i] = split_rules.stratified_few_shot_sample(
                indices, nb_val, cls=i, rules=_SPLIT_RULES)
        else:
            train[i] = []
        # ===================================================================
        if i in IR_class_list:
            da_train[i] = []
            for j in range(math.ceil((200 - nlabeled) / nlabeled) + 1):
                da_train[i] += train[i]
        # test[i] = indices[nb_val:]
        # append
        if i in R_class_list:
            # no labelled samples were withdrawn for R classes, so the whole
            # class is available as unlabelled relevant-task data
            test_r[i] = indices
        else:
            test_ir[i] = indices[nb_val:]

    # Rule 3 post-condition, plus the zero-shot premise: exactly nb_val
    # labelled pixels from every IR class and exactly zero from every R class.
    split_rules.assert_balanced_few_shot(train, IR_class_list,
                                         shot_num_per_class, R_class_list)

    train_indices = []
    test_indices = []
    test_indices_r = []
    test_indices_ir = []
    da_train_indices = []
    for i in range(m):
        train_indices += train[i]
        if i in IR_class_list:
            da_train_indices += da_train[i]

        if i in R_class_list:
            test_indices_r += test_r[i]
        else:
            test_indices_ir += test_ir[i]

    np.random.shuffle(test_indices)
    np.random.shuffle(test_indices_r)
    np.random.shuffle(test_indices_ir)

    print('the number of train_indices:', len(train_indices))  # 520
    print('the number of test_indices:', len(test_indices))  # 9729
    print('the number of R task test_indices:', len(test_indices_r))  #
    print('the number of IR task test_indices:', len(test_indices_ir))  #
    print('the number of train_indices after data argumentation:', len(da_train_indices))  # 520
    print('labeled sample indices:', train_indices)


    nTrain = len(train_indices)
    nTest = len(test_indices)
    da_nTrain = len(da_train_indices)
    nTest_r = len(test_indices_r)
    nTest_ir = len(test_indices_ir)

    global N_Train
    global N_Test_r
    global N_Test_ir
    N_Train, N_Test_r, N_Test_ir = nTrain, nTest_r, nTest_ir

    # generate patch data
    imdb = {}
    imdb['data'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, nTrain + nTest_r + nTest_ir], dtype=np.float32)  # (9,9,100,n)
    imdb['Labels'] = np.zeros([nTrain + nTest_r + nTest_ir], dtype=np.int64)
    imdb['set'] = np.zeros([nTrain + nTest_r + nTest_ir], dtype=np.int64)

    # aug_data
    aug_imdb = {}
    aug_imdb['data_0'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, nTest_r], dtype=np.float32)
    aug_imdb['data_1'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, nTest_r], dtype=np.float32)
    aug_imdb['data_2'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, nTest_r], dtype=np.float32)
    aug_imdb['label'] = np.zeros([nTest_r], dtype=np.int64)

    RandPerm = train_indices + test_indices_ir + test_indices_r
    Row_loader = np.zeros([len(RandPerm), ], dtype=np.int32)
    Column_loader = np.zeros([len(RandPerm), ], dtype=np.int32)
    RandPerm = np.array(RandPerm)


    # for iSample in range(nTrain + nTest):
    for iSample in range(nTrain + nTest_r + nTest_ir):
        imdb['data'][:, :, :, iSample] = data[
                                         Row[RandPerm[iSample]] - HalfWidth:  Row[RandPerm[iSample]] + HalfWidth + 1,
                                         Column[RandPerm[iSample]] - HalfWidth: Column[
                                                                                    RandPerm[iSample]] + HalfWidth + 1,
                                         :]
        imdb['Labels'][iSample] = G[Row[RandPerm[iSample]], Column[RandPerm[iSample]]].astype(np.int64)
        Row_loader[iSample] = Row[RandPerm[iSample]]
        Column_loader[iSample] = Column[RandPerm[iSample]]

        if iSample >= nTrain + nTest_ir:
            # aug_imdb['data_1'][:, :, :, iSample - (nTrain + nTest_ir)] = utils.radiation_noise(imdb['data'][:, :, :, iSample])
            aug_imdb['data_1'][:, :, :, iSample - (nTrain + nTest_ir)] = imdb['data'][:, :, :, iSample]
            aug_imdb['data_0'][:, :, :, iSample - (nTrain + nTest_ir)] = imdb['data'][:, :, :, iSample]
            aug_imdb['data_2'][:, :, :, iSample - (nTrain + nTest_ir)] = imdb['data'][:, :, :, iSample]
            aug_imdb['label'][iSample - (nTrain + nTest_ir)] = imdb['Labels'][iSample]

    imdb['Labels'] = imdb['Labels'] - 1  # 1-16 --> 0-15
    imdb['set'] = np.hstack((np.ones([nTrain]), 2 * np.ones([nTest_ir]), 3 * np.ones([nTest_r]))).astype(np.int64)

    # aug
    #####
    aug_imdb['Row'] = Row_loader[(nTrain + nTest_ir):]
    aug_imdb['Clo'] = Column_loader[(nTrain + nTest_ir):]
    aug_imdb['label'] = aug_imdb['label'] - 1
    r_index = []
    for in_lab in range(len(R_class_list)):
        ind_i = np.where(aug_imdb['label'] == R_class_list[in_lab])[0]
        r_index.append(ind_i)
    for in_lab in range(len(R_class_list)):
        ind_i = r_index[in_lab]
        aug_imdb['label'][ind_i] = in_lab

    aug_imdb['data_0'] = aug_imdb['data_0'].transpose((3, 2, 0, 1))  # .copy()
    aug_imdb['data_1'] = aug_imdb['data_1'].transpose((3, 0, 1, 2)).copy()
    aug_imdb['data_2'] = aug_imdb['data_2'].transpose((3, 0, 1, 2)).copy()

    import pickle
    # ===== CACHE SIGNATURE =================================================
    # aug_imdb_<n>.pkl and adj_<n>.pkl are keyed by SEED INDEX only, and both
    # run_stage1.py and run_stage2.py write them to the same path. When the two
    # scripts disagreed about the split (Stage 2 kept the pre-fix sampling),
    # whichever ran first won and the other silently consumed graph data built
    # from a different partition -- 3350 nodes vs 3320 for IP/seed 1324. Same
    # filename, different contents, nothing to detect it.
    #
    # The signature makes that impossible: a cache whose split does not match
    # the one being requested is rebuilt instead of loaded. Any file written
    # before this change has no signature and is treated as legacy -> rebuilt.
    _split_sig = {'protocol': 'zeroshot-v2-rules',    # R classes contribute 0 labelled
                  'target': Target_name,
                  # the seed value too: Aug() noise comes from np.random seeded
                  # with it, so two seeds with the same split differ here
                  'seed': int(CFG.SEEDS[CFG.SEED_INDEX]),
                  'nTest_r': int(nTest_r),
                  'R': sorted(int(c) for c in R_class_list),
                  'IR': sorted(int(c) for c in IR_class_list),
                  'nb_val': int(shot_num_per_class)}
    aug_name = checkpoints_path + '/aug_imdb_'+str(iDataSet)+'.pkl'
    _cached = None
    if os.path.exists(aug_name):
        _cached = pickle.load(open(aug_name, "rb"))
        if _cached.get('_split_sig') != _split_sig:
            print(f'[cache] {os.path.basename(aug_name)} was built under a different '
                  f'split -- rebuilding.\n        on disk: {_cached.get("_split_sig")}'
                  f'\n        wanted : {_split_sig}')
            _cached = None
    if _cached is None:
        from aug import Aug
        aug_imdb['data_1'] = Aug(aug_imdb['data_1']).transpose((0, 3, 1, 2)).copy()
        aug_imdb['data_2'] = Aug(aug_imdb['data_2']).transpose((0, 3, 1, 2)).copy()
        aug_imdb['_split_sig'] = _split_sig
        pickle.dump(aug_imdb, open(aug_name, 'wb'))
    else:
        aug_imdb = _cached
    _CACHE_STATE.update(aug_rebuilt=_cached is None,
                        aug_md5=runlog.aug_hash(aug_imdb))

    #####  get graph
    def neighbour(i_r, i_c, j_r, j_c):

        return (abs(int(i_r) - int(j_r)) <= 1 and abs(int(i_c) - int(j_c)) <= 1
                and not (i_r == j_r and i_c == j_c))

    num_nodes = aug_imdb['Row'].shape[0]
    from collections import defaultdict
    adj_lists = defaultdict(set)

    adj_name = checkpoints_path + '/adj_' + str(iDataSet) + '.pkl'
    # Same signature guard. The adjacency is built from aug_imdb['Row']/['Clo'],
    # so a mismatched split gives a graph whose node ids do not address the
    # feature matrix -- silently, since both are just integers.
    _adj_cached = None
    if os.path.exists(adj_name):
        _obj = pickle.load(open(adj_name, "rb"))
        if isinstance(_obj, dict) and '_split_sig' in _obj:
            if _obj['_split_sig'] == _split_sig:
                _adj_cached = _obj['adj_lists']
            else:
                print(f'[cache] {os.path.basename(adj_name)} split mismatch -- rebuilding.')
        else:
            print(f'[cache] {os.path.basename(adj_name)} is unsigned (pre-fix) -- rebuilding.')
    if _adj_cached is None:
        start_time = time.time()
        for nod_i in range(num_nodes):
            nod_r, nod_c = aug_imdb['Row'][nod_i], aug_imdb['Clo'][nod_i]
            rows = aug_imdb['Row'][nod_i + 1:]
            clos = aug_imdb['Clo'][nod_i + 1:]

            row_index = np.where((rows <= (nod_r + 1)) & (rows >= (nod_r - 1)))[0]
            clo_index = np.where((clos <= (nod_c + 1)) & (clos >= (nod_c - 1)))[0]
            inter = np.intersect1d(row_index, clo_index)
            # print(inter)

            for nod_j in range(len(inter)):
                loc_j = (nod_i + inter[nod_j] + 1)
                j_row, j_clo = aug_imdb['Row'][loc_j], aug_imdb['Clo'][loc_j]

                if neighbour(nod_r, nod_c, j_row, j_clo):
                    # UNDIRECTED. The scan only visits pairs with j > i, and
                    # upstream added j to i's list and never i to j's, so each
                    # node kept only the neighbours that happened to come later
                    # in the sample order: ~half the edges, and ~1/(d+1) of the
                    # nodes left with no neighbours at all. Both directions are
                    # added here, which is what MEAN aggregation and
                    # random-walk co-occurrence assume.
                    adj_lists[nod_i].add(loc_j)
                    adj_lists[loc_j].add(nod_i)

        pickle.dump({'adj_lists': adj_lists, '_split_sig': _split_sig},
                    open(adj_name, 'wb'))

        adj_time = time.time()
        print('adj time: ', adj_time - start_time)
    else:
        adj_lists = _adj_cached
    _CACHE_STATE['adj_rebuilt'] = _adj_cached is None
    assert num_nodes == len(aug_imdb['Row']), (
        f'graph/feature size disagree: {num_nodes} nodes vs '
        f'{len(aug_imdb["Row"])} rows -- stale cache')
    _deg = np.array([len(adj_lists.get(_i, ())) for _i in range(num_nodes)])
    print(f'[cache] adj_lists: {len(adj_lists)} nodes with edges / {num_nodes} total')
    print(f'[adj] rule=conn8_sym  nodes={num_nodes}  edgeless={int((_deg == 0).sum())}  '
          f'mean_degree={_deg.mean():.2f}  max={int(_deg.max()) if num_nodes else 0}', flush=True)

    ###########

    Taeget_alignment_set['data'] = imdb['data'][:, :, :, 0:N_Train].transpose((3, 2, 0, 1))
    Taeget_alignment_set['label'] = imdb['Labels'][0:N_Train]

    print('Data is OK.')

    #####################################
    # del train_dataset
    r_t_ft_dataset = self_utils.fintuning_matcifar(aug_imdb['data_0'], aug_imdb['label'], aug_imdb['Row'],
                                                   aug_imdb['Clo'])
    r_t_ft_loader = torch.utils.data.DataLoader(r_t_ft_dataset, batch_size=128, shuffle=False, num_workers=0)
    r_t_ft_aug1_dataset = self_utils.fintuning_matcifar_1(aug_imdb['data_1'], aug_imdb['label'])
    r_t_aug1_loader = torch.utils.data.DataLoader(r_t_ft_aug1_dataset, batch_size=128, shuffle=False, num_workers=0)
    r_t_ft_aug2_dataset = self_utils.fintuning_matcifar_2(aug_imdb['data_2'], aug_imdb['label'])
    r_t_aug2_loader = torch.utils.data.DataLoader(r_t_ft_aug2_dataset, batch_size=128, shuffle=False, num_workers=0)

    del r_t_ft_dataset, r_t_ft_aug1_dataset, r_t_ft_aug2_dataset

    r_t_test_dataset = self_utils.matcifar_position(imdb, Row_loader[nTrain + nTest_ir:],
                                                    Column_loader[nTrain + nTest_ir:], train=2, d=3, medicinal=0)
    r_t_loader = torch.utils.data.DataLoader(r_t_test_dataset, batch_size=512, shuffle=False, num_workers=0)
    r_t_test_loader = torch.utils.data.DataLoader(r_t_test_dataset, batch_size=128, shuffle=False, num_workers=0)

    ir_t_test_dataset = self_utils.matcifar(imdb, train=3, d=3, medicinal=0)
    ir_t_loader = torch.utils.data.DataLoader(ir_t_test_dataset, batch_size=512, shuffle=False, num_workers=0)
    ir_t_test_loader = torch.utils.data.DataLoader(ir_t_test_dataset, batch_size=128, shuffle=False, num_workers=0)

    del r_t_test_dataset, ir_t_test_dataset
    del imdb


    # Data Augmentation for target domain for training
    imdb_da_train = {}
    imdb_da_train['data'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, da_nTrain],  dtype=np.float32)  # (9,9,100,n)
    imdb_da_train['Labels'] = np.zeros([da_nTrain], dtype=np.int64)
    imdb_da_train['set'] = np.zeros([da_nTrain], dtype=np.int64)

    da_RandPerm = np.array(da_train_indices)
    for iSample in range(da_nTrain):  # radiation_noise，flip_augmentation
        imdb_da_train['data'][:, :, :, iSample] = self_utils.radiation_noise(
            data[Row[da_RandPerm[iSample]] - HalfWidth:  Row[da_RandPerm[iSample]] + HalfWidth + 1,
            Column[da_RandPerm[iSample]] - HalfWidth: Column[da_RandPerm[iSample]] + HalfWidth + 1, :])
        imdb_da_train['Labels'][iSample] = G[Row[da_RandPerm[iSample]], Column[da_RandPerm[iSample]]].astype(np.int64)

    imdb_da_train['Labels'] = imdb_da_train['Labels'] - 1  # 1-16 0-15
    imdb_da_train['set'] = np.ones([da_nTrain]).astype(np.int64)
    print('ok')

    #################################################################################################
    print(imdb_da_train.keys())
    print(imdb_da_train['data'].shape)  # (9, 9, 100, 225)
    print(imdb_da_train['Labels'])


    # target data with data augmentation
    target_da_datas = np.transpose(imdb_da_train['data'], (3, 2, 0, 1))  # (9,9,100, 1800)->(1800, 100, 9, 9)
    print(target_da_datas.shape)
    target_da_labels = imdb_da_train['Labels']  # (1800,)
    print('target data augmentation label:', target_da_labels)

    target_da_train_set = {}
    clas = IR_class_list
    for class_, path in zip(target_da_labels, target_da_datas):
        # if class_ not in target_da_train_set:  # append dic
        if class_ not in target_da_train_set and class_ in clas:
            target_da_train_set[class_] = []
        if class_ in clas:
            target_da_train_set[class_].append(path)

    target_da_metatrain_data = target_da_train_set
    print(target_da_metatrain_data.keys())

    target_da_train_set2 = {}
    clas = R_class_list
    for class_, path in zip(target_da_labels, target_da_datas):
        # if class_ not in target_da_train_set:  # append dic
        if class_ not in target_da_train_set2 and class_ in clas:
            target_da_train_set2[class_] = []
        if class_ in clas:
            target_da_train_set2[class_].append(path)
    target_da_metatrain_data2 = target_da_train_set2

    # target domain : batch samples for domian adaptation
    print(imdb_da_train['data'].shape)  # (9, 9, 100, 225)
    print(imdb_da_train['Labels'])
    target_dataset = self_utils.matcifar(imdb_da_train, train=1, d=3, medicinal=0)
    target_loader = torch.utils.data.DataLoader(target_dataset, batch_size=Batch_size, shuffle=True, num_workers=0,
                                                drop_last=True)
    del target_dataset


    # return train_loader, r_t_test_loader, ir_t_test_loader, imdb_da_train, G, RandPerm, Row, Column, nTrain
    # return r_t_test_loader, ir_t_test_loader, imdb_da_train, G, RandPerm, Row, Column, nTrain
    return r_t_test_loader, r_t_loader, ir_t_test_loader, ir_t_loader, imdb_da_train, G, RandPerm, Row, Column, \
           r_t_ft_loader, r_t_aug1_loader, r_t_aug2_loader, aug_imdb, adj_lists, target_da_metatrain_data, target_da_metatrain_data2, target_loader


crossEntropy = nn.CrossEntropyLoss().cuda()
domain_criterion = nn.BCEWithLogitsLoss().cuda()


# run 10 times
nDataSet = CFG.N_SEEDS
EPISODE = CFG.EPISODES
EPISODE_stage2 = 1

MSE_max = 100000
# all data
acc = np.zeros([nDataSet, 1])
A = np.zeros([nDataSet, CLASS_NUM])
k = np.zeros([nDataSet, 1])

# R_task data
acc_r = np.zeros([nDataSet, 1])
A_r = np.zeros([nDataSet, R_task])
k_r = np.zeros([nDataSet, 1])

# IR_task data
acc_ir = np.zeros([nDataSet, 1])
A_ir = np.zeros([nDataSet, IR_task])
k_ir = np.zeros([nDataSet, 1])

best_predict_r, best_predict_ir, best_predict_all = [], [], []
best_R_predict, best_IR_predict, best_all_pred = [], [], []
best_episdoe_record = [i for i in range(10)]
best_acc_all = 0.0
best_G, best_RandPerm, best_Row, best_Column, best_nTrain = None, None, None, None, None

# seeds = [1330, 1220, 1336, 1337, 1224, 1236, 1226, 1235, 1233, 1229]
# seeds_class = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21]  # 2 3
# ONE-ELEMENT list: this session runs exactly SEEDS[SEED_INDEX], and
# iDataSet is therefore always 0. Change config.SEED_INDEX, not this.
seeds = [CFG.SEEDS[CFG.SEED_INDEX]]
print(f'[seed] SEED_INDEX={CFG.SEED_INDEX} -> seed value {seeds[0]}', flush=True)
# seeds = [123, 152, 166, 172, 284, 365, 377, 101, 256, 258]
# seeds = [2345, 2346, 2347, 2348, 2349]  # 2346
######
X = []
Y_inter = []
Y_intra = []
Y_cls = []

losses_record = np.zeros([EPISODE, 4])
loss_x = np.transpose(np.arange(0, EPISODE))

import scipy.sparse as sp
def normalize(mx):  # 归一化
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx

# train


os.makedirs(CFG.LOG_ROOT, exist_ok=True)
_logf = open(f"{CFG.LOG_ROOT}/stage1_{CFG.TARGET}_seed{CFG.SEED_INDEX}_"
             f"{runlog.run_label()}_{time.strftime('%Y%m%d_%H%M%S')}.log", 'a')
def log(*a):
    msg = ' '.join(str(x) for x in a)
    print(msg, flush=True)
    _logf.write(msg + '\n'); _logf.flush()

log('[cfg]', CFG.summary())


def _write_state(path, episode, keeper, history, done, reason, **kw):
    """Atomic state write. Everything selection needs to survive a disconnect
    lives here (incumbent score + episode, eval history), plus the arm that
    wrote it: adv_mode and bridge_arch (v3: stage count + SpeAttn tokens) are
    checked on resume, by the "done" skip and by Stage 2; seq_backbone is a
    record for humans (the seed folder already separates the backbones)."""
    payload = {'episode': int(episode),
               'done': bool(done),
               'stop_reason': reason,
               'metric': CFG.CKPT_METRIC,
               'adv_mode': CFG.ADV_MODE,
               'seq_backbone': CFG.SEQ_BACKBONE,
               'bridge_arch': CFG.bridge_arch(),
               'codebase': CFG.CODEBASE,
               # seed_index / seed: the state says which seed VALUE it was
               # trained on (check_seed)
               **CFG.seed_record(),
               'ckpt': keeper.to_state(),
               'eval_history': history}
    payload.update(kw)
    with open(path + '.tmp', 'w') as f:
        json.dump(payload, f)
    os.replace(path + '.tmp', path)


for iDataSet in range(nDataSet):
    # A seed whose state file says it reached EPISODE is done. Skip it before
    # touching the data loaders -- get_train_test_loader rebuilds the aug_imdb
    # and adjacency caches, which is minutes of work for a seed with nothing
    # left to do. This is what makes "just rerun the script" cheap after a
    # Colab disconnect.
    _sf = f'{CFG.checkpoints_path(Target_name)}/_state_{iDataSet}.json'
    if os.path.exists(_sf):
        _st = json.load(open(_sf))
        # Before the skip: a finished seed from another ADV_MODE arm must not
        # be skipped as "done" -- Stage 2 would then evaluate that arm's
        # weights under this arm's name.
        ckptmod.check_adv_mode(_st, CFG.ADV_MODE)
        # v3: nor one trained by a different bridge (e.g. a v2 seed: 3 stages,
        # 8 groups) -- Stage 2 would then score it under this arm's name.
        ckptmod.check_bridge_arch(_st, CFG.bridge_arch())
        # Nor one trained on another seed (index and value are both checked),
        # nor one selected under a checkpoint gate (earlier builds: ep 1000).
        CFG.check_seed(_st)
        CFG.check_no_gate(_st)
        # Same for a seed finished by a codebase that still had patience: it
        # may have stopped before EPISODE, so it is not this experiment.
        if (_st.get('ckpt') or {}).get('patience') not in (None, 0):
            raise RuntimeError(
                f'{_sf} was written with patience={_st["ckpt"]["patience"]} ep; this '
                f'codebase trains every seed to the full {EPISODE} episodes. Remove '
                f'this checkpoint folder, or use the codebase that wrote it.')
        if _st.get('done'):
            _b = (_st.get('ckpt') or {}).get('best_score')
            log(f'[skip] seed {iDataSet+1}/{nDataSet} already complete '
                f'({_st.get("stop_reason", "completed")}, best '
                f'{_st.get("metric", "?")} {_b if _b is None else round(_b, 4)})')
            continue

    log(f'\n{"="*70}\nSEED {iDataSet+1}/{nDataSet}  (seed={seeds[iDataSet]})\n{"="*70}')
    # Run record (runlog.py). Loaded before any compute, so a record that
    # belongs to a different target/seed/backbone fails here, not after training.
    _rec = runlog.load(checkpoints_path)

    
    IR_class_list, R_class_list, _split_report = split_rules.build_valid_split(
        seeds[iDataSet], target=Target_name, class_num=class_num,
        ir_task=IR_task, r_task=R_task, method=Select_Method)
    for _line in _split_report:
        log('  ', _line)
    log(f'   IR classes {IR_class_list}')
    log(f'   R  classes {R_class_list}')

    np.random.seed(seeds[iDataSet])
    torch.manual_seed(seeds[iDataSet]); torch.cuda.manual_seed_all(seeds[iDataSet])

    # get_train_test_loader also relies on the module-global `iDataSet` (used to
    # name its aug/adj disk caches, e.g. aug_imdb_<iDataSet>.pkl) -- it is picked
    # up from this loop's own `for iDataSet in range(nDataSet):`, not passed in,
    # so it must NOT be passed as a keyword here. And its actual return tuple is
    # 17 values, not the 18 this used to try to unpack -- match it exactly.
    (r_t_test_loader, r_t_loader, ir_t_test_loader, ir_t_loader, imdb_da_train,
     G, RandPerm, Row, Column, r_t_ft_loader, r_t_aug1_loader, r_t_aug2_loader,
     aug_imdb, adj_lists, target_da_metatrain_data, target_da_metatrain_data2,
     target_loader) = get_train_test_loader(
        Data_Band_Scaler=Data_Band_Scaler, GroundTruth=GroundTruth,
        class_num=TEST_CLASS_NUM, shot_num_per_class=TEST_LSAMPLE_NUM_PER_CLASS)

    # T_r_data/T_r_labels are likewise not returned -- get_train_test_loader
    # writes them as a side effect into Taeget_alignment_set (a module-global
    # dict created before the function is defined), which is read here right
    # after the call. Same pattern as run_stage2.py.
    T_r_data, T_r_labels = Taeget_alignment_set['data'], Taeget_alignment_set['label']

    model = ZSDAModel(Target_name, IR_task, R_task, IR_list=IR_class_list,

                      R_list=R_class_list, T_r_data=T_r_data, T_r_labels=T_r_labels,
                      adj_lists=adj_lists, path=checkpoints_path)

    # ---- pre-flight ------------------------------------------------------
    assert {'bridge', *CFG.F_DI_DISCRIMINATORS} <= set(model.model_names), model.model_names
    assert model.adv_mode == CFG.ADV_MODE, (model.adv_mode, CFG.ADV_MODE)
    # Real wavelengths were installed by ZSDAModel.__init__ from config; there
    # is no other source, so no set_wavelengths() call is needed here.
    model.load_hypersl_checkpoint(CFG.HYPERSL_CKPT)
    model.verify_optimizer_wiring()
    if iDataSet == 0:
        # Stage 1 only, and only once: this runs a REAL update() on synthetic
        # noise. Correct here (we are about to train anyway); never in Stage 2.
        model.verify_bridge_trains(batch=2)
        # Reads the gradients that step left on the discriminators, and clears
        # the Test 2 weight counters so the noise step is not logged.
        model.verify_adversary()
    _rec['meta'] = runlog.meta(IR_class_list, R_class_list)
    _rec['model'] = runlog.params(model)
    log(f"[runlog] {runlog.run_label()} | seq stages {_rec['model']['seq_stages']:,} params | "
        f"trainable bridge {_rec['model']['bridge_trainable']:,} | "
        f"all trainable {_rec['model']['all_trainable']:,}")

    # ---- Patch embedding cache -----------------------------------------------
    # metatrain_data[class][i]          (128, 9, 9) numpy array, source domain
    # target_da_metatrain_data[class][i](C_tgt, 9, 9) numpy array, target IR
    #
    # Both dicts are fully available here: metatrain_data is built before the
    # seed loop; target_da_metatrain_data was returned by get_train_test_loader
    # above. build_patch_cache() runs the frozen HyperSL encoder exactly once
    # per patch and stores (B, 9, 9, hypersl_dim) fp16 tensors on CPU.
    # sample_cached_episode() replaces the per-episode Task→DataLoader path.
    log('[cache] building patch embeddings through frozen HyperSL encoder...')
    model.build_patch_cache(metatrain_data, target_da_metatrain_data, verbose=True)

    # ---- Scene cache for test() -------------------------------------------
    # Encode the padded target scene once for the whole session, then tell the
    # model which (row, col) each test-loader ordinal corresponds to.
    #
    # Row_loader / Column_loader are not returned by get_train_test_loader, but
    # they are trivially reconstructed: the function builds them as
    # Row[RandPerm[i]] / Column[RandPerm[i]], and both Row/Column and RandPerm
    # ARE returned. N_Train / N_Test_ir / N_Test_r are module globals the same
    # function assigns, and imdb['set'] is laid out
    #     [1]*nTrain + [2]*nTest_ir + [3]*nTest_r
    # so ir_t_test_loader (set==2) covers [nTrain, nTrain+nTest_ir) and
    # r_t_test_loader (set==3) covers [nTrain+nTest_ir, end) -- in order,
    # because both loaders are shuffle=False.
    if _SCENE_EMB is None:
        _SCENE_EMB = model.build_scene_cache(_PADDED_SCENE, half=_HALF, verbose=True)
        log(f'[scene] encoded once: {tuple(_SCENE_EMB.shape)} fp16 CPU, '
            f'{_SCENE_EMB.numel() * 2 / 1e6:.1f} MB -- reused for all seeds')
    else:
        model.attach_scene_cache(_SCENE_EMB, half=_HALF)
        log('[scene] reusing scene encoding from the first seed')

    _row_loader = Row[RandPerm]
    _col_loader = Column[RandPerm]
    _ir_slice = slice(N_Train, N_Train + N_Test_ir)
    _r_slice = slice(N_Train + N_Test_ir, N_Train + N_Test_ir + N_Test_r)
    model.set_eval_gather(r_rows=_row_loader[_r_slice], r_cols=_col_loader[_r_slice],
                          ir_rows=_row_loader[_ir_slice], ir_cols=_col_loader[_ir_slice])
    log(f'[scene] eval gather set: R {N_Test_r} patches, IR {N_Test_ir} patches')

    # ---- checkpoint selection --------------------------------------------
    # Best checkpoint over every evaluation: no gate, no early stopping. See
    # ckpt.py and the STAGE 1 CHECKPOINT SELECTION block in config.py.
    keeper = ckptmod.BestCheckpoint(root=checkpoints_path, metric=CFG.CKPT_METRIC,
                                  log=log, adv_mode=CFG.ADV_MODE)
    live_dir = f'{checkpoints_path}/live'
    log(f'[ckpt] no gate: every evaluation (ep 1, then every {CFG.TEST_EVERY}) can be '
        f'selected | no early stopping: trains all '
        f'{EPISODE} episodes | keep the BEST checkpoint on '
        f'{CFG.CKPT_METRIC} -- {ckptmod.BestCheckpoint.METRICS[CFG.CKPT_METRIC]}')

    # ---- resume ----------------------------------------------------------
    # Sessions die. State is written next to the weights every TEST_EVERY
    # episodes, so an interrupted seed resumes instead of restarting.
    #
    # Two changes from the previous behaviour, both correctness fixes:
    #  * the LIVE iterate is restored, not the best one. The old path reloaded
    #    stage1<i>__*.pth, which was only rewritten on a new best -- so every
    #    reconnect silently rewound training to the last best episode and
    #    replayed the interval.
    #  * ckpt.load_nets is used instead of model.load_networks, which skips
    #    D_D/D_R/D_IR by design (Stage 2 does not use them). For a resume that
    #    left the three discriminators at random init while the generator
    #    carried on -- restarting the adversarial game against a fresh opponent
    #    on every reconnect.
    state_f = f'{checkpoints_path}/_state_{iDataSet}.json'
    start_ep = 0
    stop_reason = 'completed'
    if os.path.exists(state_f):
        st = json.load(open(state_f))
        start_ep = st['episode'] + 1
        # Before any weights are read: a state from another bridge fails here
        # with a plain message instead of a key-mismatch error in load_nets.
        ckptmod.check_bridge_arch(st, CFG.bridge_arch())
        # ... and one trained on another seed, or under a checkpoint gate.
        CFG.check_seed(st)
        CFG.check_no_gate(st)
        if st.get('ckpt'):
            keeper.from_state(st['ckpt'])
        if os.path.isdir(live_dir):
            ckptmod.load_nets(model, live_dir, strict=True, verbose=False)
            # model.global_step is not saved. cond_entropy does not read it
            # (it only ended the removed cond_warmup warm-up), but it is kept equal to
            # the fresh path's value (episode e -> e + 1, one step spent by
            # verify_bridge_trains) so the counter in the log stays truthful.
            model.global_step = start_ep + 1
            if st.get('codebase') not in (None, CFG.CODEBASE):
                log(f'[resume] note: this seed was started by {st.get("codebase")}; '
                    f'continuing it with {CFG.CODEBASE} (same bridge -- checked -- and objective)')
            log(f'[resume] seed {iDataSet} from episode {start_ep}/{EPISODE} '
                f'(live iterate, all {len(ckptmod.model_names(model))} networks) '
                f'| global_step -> {model.global_step}')
        else:
            # Pre-checkpointing state file, or the live dir was lost. Refuse
            # resume from weights that do not correspond to `episode`.
            raise RuntimeError(
                f'{state_f} says episode {st["episode"]} but {live_dir} does not '
                f'exist. Delete the seed directory to retrain from scratch.')
        log(f'[resume] best {CFG.CKPT_METRIC} {keeper.best_score:.4f} at ep '
            f'{keeper.best_episode + 1} ({keeper.stalled_for(start_ep - 1)} ep ago), '
            f'{keeper.n_offers} evaluations so far')
        if st.get('done'):
            log(f'[skip] seed already marked done')

    losses_record = np.zeros([EPISODE, 4])
    # source_loader is the module-level Chikusei loader built once, before this
    # per-seed loop (line ~201) -- it is not, and was never, something
    # get_train_test_loader() returns per seed. Note source_iter/target_iter
    # are never actually consumed below either (the update loop pulls its
    # batches from self_utils.Task/get_HBKC_data_loader instead) -- same as
    # upstream, where the equivalent lines are dead/vestigial too.
    source_iter, target_iter = iter(source_loader), iter(target_loader)
    t0 = time.time()

    eval_history = []
    if os.path.exists(state_f):
        eval_history = [list(map(float, r))
                        for r in json.load(open(state_f)).get('eval_history', [])]
    last_episode = start_ep - 1

    # ---- run record: this session's entry ----------------------------------
    # Peak memory is reset HERE so it measures the training loop (bridge, heads,
    # optimizers, eval), not the one-off scene encoding above -- that is the
    # same for both backbones and would hide the difference.
    torch.cuda.reset_peak_memory_stats()
    _s1 = _rec.setdefault('stage1', {})
    _sess = dict(started=runlog.now(), gpu=runlog.gpu_name(),
                 start_episode=start_ep + 1, end_episode=start_ep, episodes=0,
                 seconds=0.0, peak_train_mb=0.0, cache=dict(_CACHE_STATE))
    _s1.setdefault('sessions', []).append(_sess)

    def _runlog_progress(ep):
        # Written with every _state write, so a session that dies still leaves
        # its time and episode count in the record.
        _sess.update(end_episode=ep + 1, episodes=ep + 1 - start_ep,
                     seconds=round(time.time() - t0, 1),
                     peak_train_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1))
        _s1.update(done=False, episodes_run=ep + 1, eval_history=eval_history)
        runlog.save(checkpoints_path, _rec)

    log('Training...')
    for episode in range(start_ep, EPISODE):
        # --- Episode sampling via patch cache ---------------------------------
        # Replaces: Task(metatrain_data/target_da_metatrain_data) →
        #           get_HBKC_data_loader → next(iter(...)) → set_hyper_input
        # sample_cached_episode() looks up pre-encoded HyperSL embeddings and
        # transfers them to GPU; no encoder computation occurs here.
        # set_cached_input() sets the _x_is_preencoded flag so domain_
        # disentangle calls forward_from_embeddings instead of the full bridge.
        (irt_s_emb, irt_s_lab,
         irt_t_emb, irt_t_lab,
         rt_s_emb,  rt_s_lab) = model.sample_cached_episode(
            IR_class_list, R_class_list, CFG.NUM_PER_CLASS)
        model.set_cached_input(irt_s_emb, irt_s_lab,
                               irt_t_emb, irt_t_lab,
                               rt_s_emb,  rt_s_lab)
        losses = model.update()
        for li in range(4):
            losses_record[episode, li] = losses[li].cpu().detach().numpy()

        if (episode + 1) % CFG.LOG_EVERY == 0:
            eps = (episode + 1 - start_ep) / max(time.time() - t0, 1e-9)
            eta = (EPISODE - episode - 1) / max(eps, 1e-9) / 60
            # Test 2 only: mean adversarial weight per stream over the last
            # LOG_EVERY episodes (1 = full adversarial loss, 0 = no alignment).
            _w = model.pop_adv_stats()
            _w = ('' if not _w else '  | w ' + ' '.join(
                f'{k} {_w[k]:.3f}' for k in ('rt_s', 'irt_s', 'irt_t') if k in _w))
            log(f'ep {episode+1:>6}/{EPISODE}  '
                f'l1 {losses[0].item():7.4f}  l2 {losses[1].item():7.4f}  '
                f'l3 {losses[2].item():7.4f}  l4 {losses[3].item():7.4f}  '
                f'| {eps:.2f} ep/s  ETA {eta:.0f} min{_w}')

        if (episode + 1) % CFG.TEST_EVERY == 0 or episode == 0:
            # rt_s_emb / rt_s_lab are the source R-task embeddings from the
            # most recent episode sample. Passing rt_s_preencoded=True tells
            # test() to call forward_from_embeddings directly instead of
            # running encode_patches again.
            (R_acc, R_di_acc, IR_acc, IR_di_acc, R_pred, R_lab,
             IR_pred, IR_lab, s2t) = model.test(
                r_t_test_loader, 'rt', ir_t_test_loader, 'irt',
                rt_s_data=rt_s_emb, rt_s_lab=rt_s_lab,
                rt_s_preencoded=True)
            log(f'   test  R {R_acc:6.2f}  R_di {R_di_acc:6.2f}  '
                f'IR {IR_acc:6.2f}  IR_di {IR_di_acc:6.2f}')

            eval_history.append([episode + 1, float(R_acc), float(R_di_acc),
                                 float(IR_acc), float(IR_di_acc)])

            # ---- LIVE iterate: rewritten every eval, regardless of score ----
            # This is the resume point. It is deliberately NOT the selected
            # checkpoint: resuming from the best-so-far rewinds training and
            # replays the interval since that episode.
            ckptmod.save_nets(model, live_dir)

            # ---- offer to the incumbent (every evaluation, no gate) --------
            admitted, sc = keeper.offer(episode, model, R_acc=R_acc, IR_acc=IR_acc)
            if admitted:
                log(f'   [ckpt] NEW BEST  {CFG.CKPT_METRIC} {sc:6.3f} '
                    f'@ ep {keeper.best_episode+1}  '
                    f'({keeper.n_offers} evaluations)')
            else:
                log(f'   [ckpt] kept      {CFG.CKPT_METRIC} {sc:6.3f} '
                    f'<= best {keeper.best_score:6.3f} @ ep {keeper.best_episode+1}  |  '
                    f'{keeper.stalled_for(episode)} ep since last improvement')

            # Atomic write: a disconnect mid-write must not leave a state file
            # that parses but holds a truncated episode number.
            _write_state(state_f, episode, keeper, eval_history,
                         done=False, reason='running')
            _runlog_progress(episode)
            # No early stopping: the loop always runs to EPISODE.
            last_episode = episode

    # The last evaluation is at EPISODE (TEST_EVERY divides it), so a finished
    # loop leaves last_episode = EPISODE - 1. Anything else means the budget
    # was not reached and the seed must not be marked done.
    if last_episode != EPISODE - 1:
        raise RuntimeError(f'Stage 1 loop ended at episode {last_episode + 1}, '
                           f'expected {EPISODE}; seed not marked done')
    log(f'[stop] completed the full budget: {EPISODE} episodes (no early stopping)')

    _train_seconds = time.time() - t0                      # loop only
    _train_peak_mb = torch.cuda.max_memory_allocated() / 2 ** 20

    _rtag = f'{Target_name}_seed{CFG.SEED_INDEX}_{runlog.run_label()}'
    np.save(f'{CFG.RESULT_ROOT}/losses_stage1_{_rtag}.npy',
            losses_record[:last_episode + 1])
    np.save(f'{CFG.RESULT_ROOT}/evalhistory_stage1_{_rtag}.npy',
            np.array(eval_history, dtype=np.float64))

    # =======================================================================
    # FINAL ARTIFACT: restore the best checkpoint, evaluate, hand off
    # =======================================================================
    _sample = lambda: model.sample_cached_episode(
        IR_class_list, R_class_list, CFG.NUM_PER_CLASS)
    _best_ep = keeper.materialise(model, out_dir=checkpoints_path, iter_id=iDataSet)

    # best_<i>.mat must correspond to the weights it ships with. The model now
    # holds the best checkpoint's weights, not the last iterate's, so the
    # source R-task anchors are re-sampled HERE rather than carried over from
    # whichever episode the loop ended on. These are frozen-encoder embeddings
    # (source domain, source labels), so re-sampling introduces no leakage --
    # only a different draw of source patches. Raise NUM_PER_CLASS for
    # lower-variance prototypes; the source cache holds 200 per class.
    (_, _, _, _, _rt_s, _rt_lab) = _sample()
    sio.savemat(f'{checkpoints_path}/best_{iDataSet}.mat',
                {'data':  _rt_s.detach().cpu().numpy(),
                 'label': _rt_lab.detach().cpu().numpy()})
    log(f'[ckpt] best_{iDataSet}.mat re-sampled for the selected weights '
        f'({tuple(_rt_s.shape)})')

    # Evaluate what Stage 2 will actually receive, rather than trusting the
    # score recorded at selection time (which was measured on a different
    # anchor draw).
    (R_best, R_di_best, IR_best, IR_di_best, *_ ) = model.test(
        r_t_test_loader, 'rt', ir_t_test_loader, 'irt',
        rt_s_data=_rt_s, rt_s_lab=_rt_lab, rt_s_preencoded=True)
    log(f'[ckpt] BEST CHECKPOINT  ep {_best_ep+1}   R {R_best:6.2f}  '
        f'R_di {R_di_best:6.2f}  IR {IR_best:6.2f}  IR_di {IR_di_best:6.2f}')

    # SELECTION-BIAS ESTIMATE. The selected score is an argmax over every
    # evaluation and is optimistically biased by construction; the
    # last iterate is unbiased but noisy. Logging both makes the size of the
    # bias an observable number instead of an argument.
    _last = eval_history[-1] if eval_history else [0, 0, 0, 0, 0]
    log(f'[ckpt] LAST ITERATE     ep {int(_last[0]):<5d}  R {_last[1]:6.2f}  '
        f'{"":13s}IR {_last[3]:6.2f}')
    log(f'[ckpt] selection effect  best - last = '
        f'{(IR_best if CFG.CKPT_METRIC == "IR_acc" else R_best) - (_last[3] if CFG.CKPT_METRIC == "IR_acc" else _last[1]):+.2f} '
        f'{CFG.CKPT_METRIC} points')

    _write_state(state_f, last_episode, keeper, eval_history,
                 done=True, reason=stop_reason,
                 artifact=dict(source='best_checkpoint',
                               episode=int(_best_ep) + 1,
                               R_acc=float(R_best), R_di_acc=float(R_di_best),
                               IR_acc=float(IR_best), IR_di_acc=float(IR_di_best)))
    log(f'seed {iDataSet} done ({stop_reason}): best-checkpoint IR {IR_best:.4f} '
        f'R {R_best:.4f} from ep {_best_ep+1}  ({(time.time()-t0)/60:.1f} min)')

    # ---- run record: final Stage 1 summary + bridge speed test -------------
    _sess.update(end_episode=last_episode + 1, episodes=last_episode + 1 - start_ep,
                 seconds=round(_train_seconds, 1), peak_train_mb=round(_train_peak_mb, 1),
                 finished=runlog.now())
    _rec['stage1'] = {**runlog.stage1_from_state(checkpoints_path, iDataSet, backfill=False),
                      'sessions': _s1['sessions']}
    _n_ep = sum(s['episodes'] for s in _s1['sessions'])
    _n_sec = sum(s['seconds'] for s in _s1['sessions'])
    log(f'[runlog] stage 1 {runlog.run_label()}: {_n_ep} episodes in {_n_sec / 60:.1f} min '
        f'over {len(_s1["sessions"])} session(s) = {_n_sec / max(_n_ep, 1):.3f} s/episode | '
        f'peak training memory {max(s["peak_train_mb"] for s in _s1["sessions"]):.0f} MB')
    if CFG.RUN_BENCH:
        try:
            _b = runlog.bench_bridge(model.netbridge, batch=CFG.NUM_PER_CLASS * IR_task)
            _rec.setdefault('bench', {})[_b['gpu']] = _b
            log(runlog.bench_line(_b))
        except Exception as _e:
            log(f'[bench] skipped: {_e!r}')
    log(f'[runlog] {runlog.save(checkpoints_path, _rec)}')

log('\n===== STAGE 1 COMPLETE =====')
log(f'checkpoints: {checkpoints_path}')
