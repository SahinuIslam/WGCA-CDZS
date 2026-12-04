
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
# TF32 must be enabled in THIS process -- a notebook cell does nothing, since
# `!python run_stage2.py` is a separate interpreter. A100 fp32 peak is 19.5
# TFLOPS; with TF32 it is 156. The frozen encoder is inference-only here.
_torch.backends.cuda.matmul.allow_tf32 = True
_torch.backends.cudnn.allow_tf32 = True
_torch.set_float32_matmul_precision('high')

import config as CFG
import split_rules
from model.wgca_cdzs import ZSDAModel
import runlog
# Filled by get_train_test_loader: was the R-pixel cache rebuilt this run,
# and the hash of what it holds. Goes into the run record.
_CACHE_STATE = {}

import time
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
    print(math.ceil((200 - nlabeled) / nlabeled) + 1)  # 返回数字的上入整数。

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
    # MUST match run_stage1.py exactly. These caches are keyed by seed index
    # only and both scripts write the same path, so when the two disagreed
    # about the split, whichever ran first won and the other silently consumed
    # a graph built from a different partition. The signature turns that from
    # a silent shape mismatch into a rebuild.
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
    # Same signature guard as run_stage1.py.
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
for iDataSet in range(nDataSet):
    # load target domain data for training and testing
    # IDENTICAL derivation to run_stage1.py -- same function, same seed, same
    # rule table. Stage 1 and Stage 2 disagreeing about the split is exactly
    # the bug documented in get_train_test_loader's cache-signature comment
    # (3350 vs 3320 nodes on IP/1324), so there is one implementation and both
    # scripts call it.
    IR_class_list, R_class_list, _split_report = split_rules.build_valid_split(
        seeds[iDataSet], target=Target_name, class_num=class_num,
        ir_task=IR_task, r_task=R_task, method=Select_Method)
    for _line in _split_report:
        print('  ', _line)
    print("IR_task classes: ", IR_class_list)
    print("R_task classes: ", R_class_list)
    # Run record (runlog.py): loaded before any compute so a record from a
    # different target/seed/backbone fails here.
    _rec = runlog.load(checkpoints_path)

    np.random.seed(seeds[iDataSet])
    # np.random.seed(1320)

    r_t_test_loader, r_t_loader, ir_t_test_loader, ir_t_loader, imdb_da_train, G, RandPerm, Row, Column, r_t_ft_loader, \
    r_t_aug1_loader, r_t_aug2_loader, aug_imdb, adj_lists, target_da_metatrain_data, target_da_metatrain_data2, target_loader = get_train_test_loader(
        Data_Band_Scaler=Data_Band_Scaler, GroundTruth=GroundTruth, class_num=class_num,
        shot_num_per_class=TEST_LSAMPLE_NUM_PER_CLASS)

    cfg = Target_name
    T_r_data, T_r_labels = Taeget_alignment_set['data'], Taeget_alignment_set['label']


    last_accuracy = 0.0
    best_episdoe = 0
    train_loss = []
    test_acc = []
    S2T_list = []

    running_D_loss, running_F_loss = 0.0, 0.0
    running_label_loss = 0
    running_domain_loss = 0
    total_hit, total_num = 0.0, 0.0
    test_acc_list = []

    best_R_data, best_R_lab = None, None

    source_iter = iter(source_loader)
    target_iter = iter(target_loader)
    len_dataloader = min(len(source_loader), len(target_loader))
    train_start = time.time()

    # # stage 1
    # model = ZSDAModel(cfg, IR_task, R_task, IR_list=IR_class_list, R_list=R_class_list, T_r_data=T_r_data,
    #                   T_r_labels=T_r_labels, adj_lists=adj_lists,
    #                   path=checkpoints_path)
    # print("Training...")
    # for episode in range(EPISODE):  # EPISODE = 90000
    #     # get domain adaptation data from  source domain and target domain
    #     try:
    #         source_data, source_label = source_iter.next()
    #     except Exception as err:
    #         source_iter = iter(source_loader)
    #         source_data, source_label = source_iter.next()
    #
    #     try:
    #         target_data, target_label = target_iter.next()
    #     except Exception as err:
    #         target_iter = iter(target_loader)
    #         target_data, target_label = target_iter.next()
    #
    #     # source domain zero-shot + domain adaptation
    #     # get zero-shot classification samples
    #     S_ir_task = self_utils.Task(metatrain_data, CLASS_NUM, IR_task, 0, 20, 1, IR_class_list=IR_class_list)  # 5， 1，15
    #     S_ir_dataloader = self_utils.get_HBKC_data_loader(S_ir_task, num_per_class=CFG.NUM_PER_CLASS, split="all", shuffle=True)
    #
    #     S_r_task = self_utils.Task(metatrain_data, CLASS_NUM, IR_task, 0, 20, 2, R_class_list=R_class_list)  # 5， 1，15
    #     S_r_dataloader = self_utils.get_HBKC_data_loader(S_r_task, num_per_class=CFG.NUM_PER_CLASS, split="all", shuffle=True)
    #
    #     T_ir_task = self_utils.Task(target_da_metatrain_data, CLASS_NUM, IR_task, 0, 20, 3, IR_class_list=IR_class_list)
    #     T_ir_dataloader = self_utils.get_HBKC_data_loader(T_ir_task, num_per_class=CFG.NUM_PER_CLASS, split="all", shuffle=True)
    #
    #     S_ir_data, S_ir_labels = S_ir_dataloader.__iter__().next()  # (5, 100, 9, 9)
    #     S_r_data, S_r_labels = S_r_dataloader.__iter__().next()
    #
    #     T_ir_data, T_ir_labels = T_ir_dataloader.__iter__().next()  # (5, 100, 9, 9)
    #     # T_r_data, T_r_labels = T_r_dataloader.__iter__().next()
    #
    #     best_R_data, best_R_lab = S_r_data.numpy(), S_r_labels.numpy()
    #
    #     model.set_hyper_input(irt_s=S_ir_data, irt_s_lab=S_ir_labels, irt_t=T_ir_data, irt_t_lab=T_ir_labels,
    #                           rt_s=S_r_data, rt_s_lab=S_r_labels)
    #     losses = model.update()
    #     # model.update()
    #     losses_record[episode, 0] = losses[0].cpu().detach().numpy()
    #     losses_record[episode, 1] = losses[1].cpu().detach().numpy()
    #     losses_record[episode, 2] = losses[2].cpu().detach().numpy()
    #     losses_record[episode, 3] = losses[3].cpu().detach().numpy()
    #
    #     # print('episode {:>3d}:  loss1: {:6.4f}, '
    #     #       'loss2: {:6.4f}, loss3: {:6.4f}, loss4: {:6.4f}'.format(
    #     #     episode + 1, losses[0].item(),
    #     #     losses[1].item(), losses[2].item(), losses[3].item()))
    #
    #     # #test
    #     #
    #     if (episode + 1) % 100 == 0 or episode == 0:
    #         # test
    #         print("Testing ...")
    #         train_end = time.time()
    #         # network.eval()
    #         total_rewards = 0
    #         counter = 0
    #         accuracies = []
    #         predict = np.array([], dtype=np.int64)
    #         labels = np.array([], dtype=np.int64)
    #
    #         R_accuracy, R_di_accuracy, IR_accuracy, IR_di_accuracy, \
    #         R_predict, R_labels, IR_predict, IR_labels, s2t_list = model.test(r_t_test_loader, 'rt', ir_t_test_loader, 'irt',
    #                                                                           rt_s_data=S_r_data, rt_s_lab=S_r_labels, )
    #         print('Testing:  R_accuracy : {:6.4f}, R_di_accuracy : {:6.4f}, IR_accuracy : {:6.4f}, IR_di_accuracy : {:6.4f}'.format(
    #             R_accuracy, R_di_accuracy, IR_accuracy, IR_di_accuracy))
    #
    #         all_label = np.concatenate((IR_labels, R_labels), axis=0)
    #         all_pred = np.concatenate((IR_predict, R_predict), axis=0)
    #         all_acc = np.sum(all_label == all_pred) / all_pred.shape[0]
    #         if IR_accuracy > last_accuracy:  # or R_di_accuracy > last_accuracy:
    #         # if R_di_accuracy > last_accuracy:  # or R_di_accuracy > last_accuracy:
    #             # save networks
    #             model.save_networks(epoch=episode, iter=iDataSet)
    #             print("save networks for episode:", episode)
    #             sio.savemat(checkpoints_path+'/best_'+str(iDataSet)+'.mat', {'data': best_R_data, 'label': best_R_lab})
    #             print("save data for episode:", episode)
    #
    #             last_accuracy = IR_accuracy
    #             S2T_list = s2t_list
    #
    #             best_episdoe = episode
    #             acc_r[iDataSet] = R_accuracy
    #             C_r = metrics.confusion_matrix(R_labels, R_predict)
    #             A_r[iDataSet, :] = np.diag(C_r) / np.sum(C_r, 1, dtype=float)
    #             k_r[iDataSet] = metrics.cohen_kappa_score(R_labels, R_predict)
    #
    #             acc_ir[iDataSet] = IR_accuracy
    #             C_ir = metrics.confusion_matrix(IR_labels, IR_predict)
    #             A_ir[iDataSet, :] = np.diag(C_ir) / np.sum(C_ir, 1, dtype=float)
    #             k_ir[iDataSet] = metrics.cohen_kappa_score(IR_labels, IR_predict)
    #
    #             # all data
    #             all_label = np.concatenate((IR_labels, R_labels), axis=0)
    #             all_pred = np.concatenate((IR_predict, R_predict), axis=0)
    #
    #             acc[iDataSet] = np.sum(all_label == all_pred) / all_pred.shape[0]
    #             C = metrics.confusion_matrix(all_label, all_pred)
    #             A[iDataSet, :] = np.diag(C) / np.sum(C, 1, dtype=float)
    #             k[iDataSet] = metrics.cohen_kappa_score(all_label, all_pred)
    #
    #             best_R_predict, best_IR_predict, best_all_pred = R_predict, IR_predict, all_pred
    #             best_episdoe_record[iDataSet] = best_episdoe + 1
    #         print('best episode:[{}], best R_accuracy={}, best R_di_accuracy={}'.format(best_episdoe + 1, last_accuracy, R_di_accuracy))
    #         print('best episode:[{}], best IR_accuracy={}, best IR_di_accuracy={}, all_accuracy={}'.format(best_episdoe + 1, IR_accuracy,
    #                                                                                     IR_di_accuracy, acc[iDataSet]))
    #
    # del model

    # stage 2
    model = ZSDAModel(cfg, IR_task, R_task, IR_list=IR_class_list, R_list=R_class_list, T_r_data=T_r_data,
                      T_r_labels=T_r_labels, adj_lists=adj_lists, path=checkpoints_path)

    # ===== Stage 2 pre-flight ===============================================
    assert {'bridge', *CFG.F_DI_DISCRIMINATORS} <= set(model.model_names), model.model_names
    # Which f_di adversary trained the Stage 1 artifact about to be loaded.
    # The discriminators are not loaded here, so nothing below would notice a
    # mismatch: a cond_warmup or Test 1 artifact would be scored and
    # printed as cond_entropy. The state file records the arm; refuse a mismatch.
    import json as _json, ckpt as _ckptmod
    _sf2 = f'{checkpoints_path}/_state_{iDataSet}.json'
    if os.path.exists(_sf2):
        _st2 = _json.load(open(_sf2))
        _ckptmod.check_adv_mode(_st2, CFG.ADV_MODE)
        print(f'[adv] Stage 1 artifact trained with ADV_MODE={CFG.ADV_MODE} '
              f'(D_fdi={"/".join(CFG.F_DI_DISCRIMINATORS)}) -- matches config')
        # v3: and by this bridge (stage count, SpeAttn tokens). load_networks
        # would also fail on the key mismatch, but this says why.
        _ckptmod.check_bridge_arch(_st2, CFG.bridge_arch())
        print(f'[backbone] Stage 1 artifact bridge {CFG.state_bridge_arch(_st2)} '
              f'-- matches config ({CFG.bridge_desc()})')
        # and on this seed (index and value), selected without a gate
        CFG.check_seed(_st2)
        CFG.check_no_gate(_st2)
        print(f'[seed] Stage 1 artifact trained on {CFG.state_seed(_st2)} -- matches config')
        # Stage 1 of this codebase has no early stopping: a finished artifact
        # covers all EPISODES. Say so, so a log shows what it is scoring.
        print(f'[adv] Stage 1 state: done={_st2.get("done")} '
              f'episodes={int(_st2.get("episode", -1)) + 1}/{CFG.EPISODES} '
              f'patience={(_st2.get("ckpt") or {}).get("patience")} '
              f'stop={_st2.get("stop_reason")!r}')
    else:
        print(f'[adv] WARNING: no {_sf2}; cannot confirm the Stage 1 artifact was '
              f'trained with ADV_MODE={CFG.ADV_MODE}')

    model.load_hypersl_checkpoint(CFG.HYPERSL_CKPT)
    model.verify_optimizer_wiring()

    # strict=True: upstream printed "not exists" and carried on, so a Stage 2
    # run with no checkpoints evaluated random weights and printed a plausible
    # accuracy. Now it raises.
    model.load_networks(iter=iDataSet, path=checkpoints_path, strict=True)

    # Read-only. Deliberately NOT verify_bridge_trains(), which runs a real
    # update() and would overwrite the checkpoint just loaded.
    model.verify_checkpoint_loaded()
    # ========================================================================
    loaddata = sio.loadmat(checkpoints_path+'/best_'+str(iDataSet)+'.mat')
    S_r_data, S_r_labels = torch.Tensor(loaddata['data']), torch.Tensor(loaddata['label']).squeeze()

    print("Testing ...")
    predict = np.array([], dtype=np.int64)
    labels = np.array([], dtype=np.int64)
    # best_<n>.mat holds PRE-ENCODED HyperSL embeddings (B, 9, 9, hypersl_dim),
    # not raw (B, C_src, 9, 9) patches -- Stage 1 writes them straight out of
    # the patch cache. rt_s_preencoded=True makes test() call
    # forward_from_embeddings directly rather than re-running encode_patches.
    #
    # This comment block MUST stay above the statement. It previously sat
    # between a backslash continuation and its continuation line. That is not a
    # syntax error -- the backslash joins line 1 to the comment line, the
    # comment is stripped, and Python re-parses the whole thing as:
    #     (R_accuracy, R_di_accuracy, IR_accuracy, IR_di_accuracy)  <- bare tuple, discarded
    #     R_predict, R_labels, IR_predict, IR_labels, S2T_list = model.test(...)
    # which is a NameError on the first line and a 5-target unpack of a
    # 9-value return on the second. It compiles cleanly and fails at runtime.
    R_accuracy, R_di_accuracy, IR_accuracy, IR_di_accuracy, \
        R_predict, R_labels, IR_predict, IR_labels, S2T_list = model.test(
            r_t_loader, 'rt', ir_t_loader, 'irt',
            rt_s_data=S_r_data, rt_s_lab=S_r_labels,
            SELF_s2t=None, rt_s_preencoded=True)
    print(
        'Pre Testing:  R_accuracy : {:6.4f}, R_di_accuracy : {:6.4f}, IR_accuracy : {:6.4f}, IR_di_accuracy : {:6.4f}'.format(
            R_accuracy, R_di_accuracy, IR_accuracy, IR_di_accuracy))

    best_acc_r_t = R_accuracy
    acc_r[iDataSet] = R_accuracy
    C_r = metrics.confusion_matrix(R_labels, R_predict)
    A_r[iDataSet, :] = np.diag(C_r) / np.sum(C_r, 1, dtype=float)
    k_r[iDataSet] = metrics.cohen_kappa_score(R_labels, R_predict)

    acc_ir[iDataSet] = IR_accuracy
    C_ir = metrics.confusion_matrix(IR_labels, IR_predict)
    A_ir[iDataSet, :] = np.diag(C_ir) / np.sum(C_ir, 1, dtype=float)
    k_ir[iDataSet] = metrics.cohen_kappa_score(IR_labels, IR_predict)

    # all data
    all_label = np.concatenate((IR_labels, R_labels), axis=0)
    all_pred = np.concatenate((IR_predict, R_predict), axis=0)

    acc[iDataSet] = np.sum(all_label == all_pred) / all_pred.shape[0]
    C = metrics.confusion_matrix(all_label, all_pred)
    A[iDataSet, :] = np.diag(C) / np.sum(C, 1, dtype=float)
    k[iDataSet] = metrics.cohen_kappa_score(all_label, all_pred)
    # all_label, all_pred, C = None, None, None
    # acc[iDataSet] = 0

    # ===== ABLATION ROW 1 : WMCA ==========================================
    # The frozen Stage 1 artifact: R from netC_R + the source->target
    # permutation, ALL over IR + R pixels. acc_r / A_r / k_r and acc / A / k
    # are overwritten by the Stage 2 numbers further down, so the handoff
    # figures are captured here, before that happens.
    _wmca = dict(
        R_OA=float(R_accuracy),
        R_AA=float(100 * np.mean(np.diag(C_r) / np.sum(C_r, 1, dtype=float))),
        R_kappa=float(100 * k_r[iDataSet].item()),
        ALL_OA=float(100 * acc[iDataSet].item()),
        ALL_AA=float(100 * np.nanmean(A[iDataSet, :])),
        ALL_kappa=float(100 * k[iDataSet].item()),
        per_class=np.round(100 * np.diag(C_r) / np.sum(C_r, 1, dtype=float), 2).tolist())
    print(f"[ablation] WMCA (Stage 1 handoff)  "
          f"R OA {_wmca['R_OA']:.2f} AA {_wmca['R_AA']:.2f} kappa {_wmca['R_kappa']:.2f}  |  "
          f"ALL OA {_wmca['ALL_OA']:.2f} AA {_wmca['ALL_AA']:.2f} kappa {_wmca['ALL_kappa']:.2f}",
          flush=True)
    print(f"[ablation] WMCA per-class R {_wmca['per_class']}", flush=True)

    best_R_predict, best_IR_predict = R_predict, IR_predict
    print('Pre testing best R_accuracy={}, best R_di_accuracy={}'.format(best_acc_r_t, R_di_accuracy))
    print('Pre testing best IR_accuracy={}, best IR_di_accuracy={}, all_accuracy={}'.format(IR_accuracy,
                                                                                            IR_di_accuracy,
                                                                                            acc[iDataSet] * 100))
    ####################################################
    batchsize = 128
    ITER = math.ceil(r_t_ft_loader.dataset.data_len / batchsize)
    # print('ITERATION: ', ITER)
    print("Fine-tuning...")

    # last_accuracy = 0.0
    # best_episdoe = 0
    # train_loss = []
    # test_acc = []
    #
    # running_D_loss, running_F_loss = 0.0, 0.0
    # running_label_loss = 0
    # running_domain_loss = 0
    # total_hit, total_num = 0.0, 0.0
    # test_acc_list = []

    # ft_iter = iter(r_t_ft_loader)
    # aug1_iter = iter(r_t_aug1_loader)
    # aug2_iter = iter(r_t_aug2_loader)
    # fi_fea, aug1_fea, aug2_fea, R_predict = model.getRTfeas(ft_iter, aug1_iter, aug2_iter, SELF_s2t=S2T_list)
    fi_fea, aug1_fea, aug2_fea, R_predict = model.getRTfeas(r_t_ft_loader, r_t_aug1_loader, r_t_aug2_loader, SELF_s2t=S2T_list, ITER=ITER)
    # ---- row-sum normalisation diagnostic + switch ------------------------
    # The upstream normalize() divides each row by the SUM of its entries
    # (GCN-style). That is only safe for non-negative features. The attention
    # fusion ends in conv+BN+ReLU, so its rows are ~non-negative. FiLM/concat
    # outputs are signed: a row whose entries nearly cancel has |sum| ~ 0, and
    # dividing by it blows that node up to an enormous norm (and can flip its
    # sign). Those outlier nodes then dominate GraphSAGE and K-Means.
    import config as _c2
    _raw = np.asarray(fi_fea, dtype=np.float64)
    _rs = np.abs(_raw.sum(1)); _l1 = np.abs(_raw).sum(1) + 1e-12
    _cancel = _rs / _l1                  # 1 = all same sign, 0 = fully cancels
    print(f'[rownorm] negative entries {100 * (_raw < 0).mean():.1f}%  '
          f'|rowsum|/L1  median {np.median(_cancel):.3g}  min {_cancel.min():.3g}  '
          f'rows <0.05: {int((_cancel < 0.05).sum())}/{len(_cancel)}')
    if getattr(_c2, 'S2_L2_NORM', False):
        # inputs are already unit-L2 from getRTfeas; skip the sign-unsafe
        # row-sum division entirely
        print('[rownorm] S2_L2_NORM=True -> row-sum normalize() SKIPPED (L2 only)')
    else:
        fi_fea = normalize(fi_fea)
        aug1_fea = normalize(aug1_fea)
        aug2_fea = normalize(aug2_fea)
        _post = np.linalg.norm(np.asarray(fi_fea), axis=1)
        print(f'[rownorm] row-sum normalize() applied -> |row| median '
              f'{np.median(_post):.3g}  max {_post.max():.3g}')

    graph_data = {}
    graph_data['fea'] = fi_fea
    graph_data['fea_aug1'] = aug1_fea
    graph_data['fea_aug2'] = aug2_fea
    graph_data['no_lab'] = R_predict
    graph_data['gt'] = aug_imdb['label']
    graph_data['row'] = aug_imdb['Row']
    graph_data['clo'] = aug_imdb['Clo']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fi_fea = torch.tensor(fi_fea).to(device)
    aug1_fea = torch.tensor(aug1_fea).to(device)
    aug2_fea = torch.tensor(aug2_fea).to(device)
    # ===== ABLATION ROW 2 : CGR ===========================================
    # Contrastive Graph Refinement -- Stage 2 on the frozen Stage 1 features:
    # a GraphSAGE module trained transductively on the unlabelled relevant-task
    # pixels with the augmented-view contrastive loss and the entropy /
    # anti-collapse regulariser, decoded by K-Means + Hungarian.
    model.graph_init(fi_fea, aug1_fea, aug2_fea, depth=1)
    R_acc, R_AA_r, R_AA, fin_lab, epoch, iteration = model.finetune(graph_data, Iter=iDataSet, Epoch=20, randomstate=seeds[iDataSet])  # seeds[0])  234

    # compute
    acc_r[iDataSet] = R_acc
    C_r = metrics.confusion_matrix(R_labels, fin_lab)
    best_C_r = C_r
    A_r[iDataSet, :] = np.diag(C_r) / np.sum(C_r, 1, dtype=float)
    k_r[iDataSet] = metrics.cohen_kappa_score(R_labels, fin_lab)

    # all data
    # all_label = np.concatenate((IR_labels, R_labels), axis=0)
    all_pred = np.concatenate((IR_predict, fin_lab), axis=0)
    all_label = np.array(all_label, dtype=np.int32)
    all_pred = np.array(all_pred, dtype=np.int32)
    acc[iDataSet] = np.sum(all_label == all_pred) / all_pred.shape[0]
    C = metrics.confusion_matrix(all_label, all_pred)
    A[iDataSet, :] = np.diag(C) / np.sum(C, 1, dtype=float)
    k[iDataSet] = metrics.cohen_kappa_score(all_label, all_pred)

    _cgr = dict(
        R_OA=float(R_acc),
        R_AA=float(100 * R_AA_r),
        R_kappa=float(100 * k_r[iDataSet].item()),
        ALL_OA=float(100 * acc[iDataSet].item()),
        ALL_AA=float(100 * np.nanmean(A[iDataSet, :])),
        ALL_kappa=float(100 * k[iDataSet].item()),
        per_class=np.round(100 * np.asarray(R_AA), 2).tolist())

    best_predict_r, best_IR_predict, best_predict_all = fin_lab, IR_predict, all_pred
    best_predict_ir = IR_predict      # the old map block read this name; it was never set
    best_G, best_RandPerm, best_Row, best_Column = G, RandPerm, Row, Column
    # Everything the classification maps need, captured while it is in scope:
    # the split/order from get_train_test_loader, the predictions in loader
    # order, the labels the metrics scored them against, and the printed OA
    # (the maps must reproduce it -- see classmap.py).
    _map_src = dict(
        G=G, Row=Row, Column=Column, RandPerm=RandPerm,
        n_train=N_Train, n_test_ir=N_Test_ir,
        ir_pred=IR_predict, r_pred=fin_lab, ir_labels=IR_labels, r_labels=R_labels,
        ir_classes=[int(c) for c in IR_class_list], r_classes=[int(c) for c in R_class_list],
        reported=dict(IR_OA=float(IR_accuracy), R_OA=float(R_acc),
                      ALL_OA=float(100 * acc[iDataSet].item())))
    # finetune() returns its FINAL loop counters, not a selected best: the
    # selection guard was removed (README fix #4), so with Epoch=20 and an
    # inner range(20) they are always 19/19 and carry no information. Not
    # printed. `acc[iDataSet]` below is the OVERALL figure over IR + R pixels.
    # acc is np.zeros([nDataSet, 1]), so acc[iDataSet] is a length-1 ARRAY.
    # A format spec on it raises TypeError, and float() on a shape-(1,) array
    # raises too under numpy >= 2. .item() is the form that works for any
    # size-1 array on every numpy version.
    print('seed {} overall (IR classifier + R clustering) OA={:.2f}'
          .format(iDataSet, 100 * acc[iDataSet].item()))

    # ===== ABLATION TABLE (this seed) =====================================
    # Cumulative. WMCA is the frozen Stage 1 artifact; CGR adds Contrastive
    # Graph Refinement (Stage 2). R covers the unlabelled relevant task, ALL
    # covers every target pixel (IR by netC_IR + R by the row's own readout).
    # NOTE two readouts: WMCA's R comes from netC_R + the source->target
    # permutation, CGR's from K-Means + Hungarian on the refined embedding.
    # Both resolve cluster naming by a one-to-one permutation, but they are not
    # the same decoder -- state that in any write-up.
    if CFG.ABLATION_TABLE:
        print('\n[ablation] ===== SEED_INDEX={} (seed value {}) target={} ====='
              .format(CFG.SEED_INDEX, seeds[iDataSet], CFG.TARGET))
        print('[ablation] {:<6} {:<30} {:>7} {:>7} {:>8} {:>8} {:>7} {:>8}'
              .format('row', 'components', 'R OA', 'R AA', 'R kappa',
                      'ALL OA', 'ALL AA', 'ALL kappa'))
        _desc = {'WMCA': 'WGE + cond align',
                 'CGR': '+ contrastive graph refine'}
        _rows = [('WMCA', _wmca), ('CGR', _cgr)]
        for _t, _v in _rows:
            print('[ablation] {:<6} {:<30} {:7.2f} {:7.2f} {:8.2f} {:8.2f} {:7.2f} {:8.2f}'
                  .format(_t, _desc.get(_t, ''), _v['R_OA'], _v['R_AA'], _v['R_kappa'],
                          _v['ALL_OA'], _v['ALL_AA'], _v['ALL_kappa']))
        for _t, _v in _rows:
            print('[ablation] per-class R {:<6} {}'.format(_t, _v['per_class']))
        print('[ablation] IR (netC_IR, frozen through Stage 2) OA {:.2f}'
              .format(float(IR_accuracy)))
        print('[ablation] ==================================================\n', flush=True)

    # ---- run record: Stage 2 entry for this arm + bridge speed test --------
    _rec['meta'] = runlog.meta(IR_class_list, R_class_list)
    _rec['model'] = runlog.params(model)
    if not _rec.get('stage1'):
        # a seed trained before run records existed: summary from _state_<i>.json
        _rec['stage1'] = runlog.stage1_from_state(checkpoints_path, iDataSet)
    _fin = np.asarray(fin_lab).astype(np.int64).ravel()
    _rec.setdefault('stage2', {})[runlog.stage2_arm()] = dict(
        finished=runlog.now(), gpu=runlog.gpu_name(),
        seconds=round(time.time() - train_start, 1),
        WMCA=_wmca, CGR=_cgr, IR_OA=float(IR_accuracy),
        largest_cluster_pct=float(100 * np.bincount(_fin).max() / max(len(_fin), 1)),
        n_R=int(len(_fin)), cache=dict(_CACHE_STATE))
    print(f'[runlog] stage 2 {runlog.run_label()} | arm {runlog.stage2_arm()} | '
          f'cache rebuilt={_CACHE_STATE.get("aug_rebuilt")} aug_md5={_CACHE_STATE.get("aug_md5")}',
          flush=True)
    if CFG.RUN_BENCH:
        try:
            _b = runlog.bench_bridge(model.netbridge, batch=CFG.NUM_PER_CLASS * IR_task)
            _rec.setdefault('bench', {})[_b['gpu']] = _b
            print(runlog.bench_line(_b), flush=True)
        except Exception as _e:
            print(f'[bench] skipped: {_e!r}', flush=True)
    print(f'[runlog] {runlog.save(checkpoints_path, _rec)}', flush=True)
    print('***********************************************************************************')

# # ac
AA_r = np.mean(A_r, 1)
AAMean_r = np.mean(AA_r, 0)
AAStd_r = np.std(AA_r)
AMean_r = np.mean(A_r, 0)
AStd_r = np.std(A_r, 0)
OAMean_r = np.mean(acc_r)
OAStd_r = np.std(acc_r)
kMean_r = np.mean(k_r)
kStd_r = np.std(k_r)
# print ("train time per DataSet(s): " + "{:.5f}".format(train_end-train_start))
# print("test time per DataSet(s): " + "{:.5f}".format(test_end-train_end))
print("R_task partition: " + ("last-batch + argmin (the last fine-tune iteration's K-Means labels every R node)"
                              if CFG.S2_FINAL_KMEANS == 'last_batch' else
                              "refit-all + argmin (K-Means refit on all R nodes)"))
print("R_task average OA: " + "{:.2f}".format(OAMean_r) + " +- " + "{:.2f}".format(OAStd_r))
print("R_task average AA: " + "{:.2f}".format(100 * AAMean_r) + " +- " + "{:.2f}".format(100 * AAStd_r))
print("R_task average kappa: " + "{:.4f}".format(100 * kMean_r) + " +- " + "{:.4f}".format(100 * kStd_r))
print("R_task accuracy for each class: ")
# for i in range(R_task):
#     print("Class " + str(R_class_list[i]) + ": " + "{:.2f}".format(100 * AMean_r[i]) + " +- " + "{:.2f}".format(100 * AStd_r[i]))
print('********************************************************')
# # ac
AA_ir = np.mean(A_ir, 1)
AAMean_ir = np.mean(AA_ir, 0)
AAStd_ir = np.std(AA_ir)
AMean_ir = np.mean(A_ir, 0)
AStd_ir = np.std(A_ir, 0)
OAMean_ir = np.mean(acc_ir)
OAStd_ir = np.std(acc_ir)
kMean_ir = np.mean(k_ir)
kStd_ir = np.std(k_ir)
# print ("train time per DataSet(s): " + "{:.5f}".format(train_end-train_start))
# print("test time per DataSet(s): " + "{:.5f}".format(test_end-train_end))
print("IR_task average OA: " + "{:.2f}".format(OAMean_ir) + " +- " + "{:.2f}".format(OAStd_ir))
print("IR_task average AA: " + "{:.2f}".format(100 * AAMean_ir) + " +- " + "{:.2f}".format(100 * AAStd_ir))
print("IR_task average kappa: " + "{:.4f}".format(100 * kMean_ir) + " +- " + "{:.4f}".format(100 * kStd_ir))
print("IR_task accuracy for each class: ")
# for i in range(IR_task):
#     print("Class " + str(IR_class_list[i]) + ": " + "{:.2f}".format(100 * AMean_ir[i]) + " +- " + "{:.2f}".format(100 * AStd_ir[i]))
print('********************************************************')
# # ac
AA = np.mean(A, 1)
AAMean = np.mean(AA, 0)
AAStd = np.std(AA)
AMean = np.mean(A, 0)
AStd = np.std(A, 0)
OAMean = np.mean(acc)
OAStd = np.std(acc)
kMean = np.mean(k)
kStd = np.std(k)
# print ("train time per DataSet(s): " + "{:.5f}".format(train_end-train_start))
# print("test time per DataSet(s): " + "{:.5f}".format(test_end-train_end))
print ("average OA: " + "{:.2f}".format(100 * OAMean) + " +- " + "{:.2f}".format(100 * OAStd))
print ("average AA: " + "{:.2f}".format(100 * AAMean) + " +- " + "{:.2f}".format(100 * AAStd))
print ("average kappa: " + "{:.4f}".format(100 * kMean) + " +- " + "{:.4f}".format(100 * kStd))
print ("accuracy for each class: ")
for i in range(CLASS_NUM):
    print("Class " + str(i) + ": " + "{:.2f}".format(100 * AMean[i]) + " +- " + "{:.2f}".format(100 * AStd[i]))

best_iDataset = 0
for i in range(len(acc)):
    print('{}:{:.2f}'.format(i, 100 * acc[i].item()))
    if acc[i] > acc[best_iDataset]:
        best_iDataset = i
print('best acc all={:.2f}'.format(100 * acc[best_iDataset].item()))
print('best episode record: {}'.format(best_episdoe_record))

#################classification map################################
# PDF maps for this seed: ground truth, IR prediction (netC_IR), R prediction
# (CGR: K-Means + Hungarian on the refined embedding), and ALL tasks together.
#
# classmap.py places every prediction on its pixel through RandPerm, proves the
# placement against the labels the metrics used, crops the patch padding, and
# refuses to write maps that do not reproduce the OA printed above. Its
# docstring lists what the upstream save_png block (removed here) got wrong:
# the IR map was never painted, so IR came out black and the ALL map showed
# ground truth on every IR pixel.
import classmap
_ms = _map_src
_maps, _mst = classmap.build_maps(
    _ms['G'], _ms['Row'], _ms['Column'], _ms['RandPerm'], _ms['n_train'], _ms['n_test_ir'],
    _ms['ir_pred'], _ms['r_pred'], _ms['ir_labels'], _ms['r_labels'],
    half_width=PATCHSIZE_half, ir_classes=_ms['ir_classes'], r_classes=_ms['r_classes'],
    gt_unpadded=GroundTruth)
print(f"\n[map] {Target_name} seed index {CFG.SEED_INDEX} (seed {seeds[0]}): "
      f"IR {_mst['n_ir']} px, R {_mst['n_r']} px, few-shot {_mst['n_train']} px kept at "
      f"their label; scene {_mst['shape'][0]}x{_mst['shape'][1]} "
      f"({PATCHSIZE_half}-px patch padding cropped)")
print('[map] alignment OK: every painted pixel carries the label its prediction was scored against')
classmap.check_scores(_mst, _ms['reported'])
print(f"[map] OA from the maps  IR {_mst['IR_OA']:.2f}  R {_mst['R_OA']:.2f}  "
      f"ALL {_mst['ALL_OA']:.2f}  == reported (IR {_ms['reported']['IR_OA']:.2f}  "
      f"R {_ms['reported']['R_OA']:.2f}  ALL {_ms['reported']['ALL_OA']:.2f})")
print(f"[map] R map pixels per predicted class (1-based) {_mst['R_counts']}")
_km_tag = 'warm' if CFG.KMEANS_WARM_START else 'fresh'
_dec_tag = 'lastbatch' if CFG.S2_FINAL_KMEANS == 'last_batch' else 'refitall'
_stem = (f"{Target_name.lower()}_seed{CFG.SEED_INDEX}_{runlog.run_label()}"
         f"_rng-{CFG.RNG_FIX}_km-{_km_tag}_dec-{_dec_tag}")
_mdir = os.path.join(CFG.RESULT_ROOT, 'maps', _stem)
_paths = classmap.write_maps(_mdir, _stem, _maps, _mst, dict(
    target=Target_name, seed_index=int(CFG.SEED_INDEX), seed=int(seeds[0]),
    run_label=runlog.run_label(), arm=f'rng-{CFG.RNG_FIX} km-{_km_tag} dec-{_dec_tag}',
    arm_full=runlog.stage2_arm(), n_classes=int(class_num),
    ir_classes=_ms['ir_classes'], r_classes=_ms['r_classes'],
    reported=_ms['reported']))
print(f"[map] wrote {_mdir}/ : " + ', '.join(os.path.basename(p) for p in _paths)
      + f', {_stem}_maps.npz', flush=True)
