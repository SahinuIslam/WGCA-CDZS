import torch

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


import time
import self_utils
from torch.utils.tensorboard import SummaryWriter
# import models
# np.random.seed(1337)
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
torch.cuda.set_device(0)

Target_name = 'PC'
checkpoints_path = './ckpt_GCC/PC'

# Select_Method = 'Seq'
Select_Method = 'Rod'
class_num = 0
IR_task, R_task = 0, 0
test_data, test_label = '', ''
if Target_name == 'UP':
    test_data = '/home/data/zhangzhiyuan/PaviaUniversity/paviaU.mat'
    test_label = '/home/data/zhangzhiyuan/PaviaUniversity/paviaU_gt.mat'
    class_num = 9
    IR_task, R_task = 5, 4
elif Target_name == "PC":
    class_num = 9
    IR_task, R_task = 5, 4
    test_data = '/home/data/zhangzhiyuan/paviaCenter/pavia.mat'
    test_label = '/home/data/zhangzhiyuan/paviaCenter/pavia_gt.mat'
elif Target_name == "SA":
    class_num = 16
    IR_task, R_task = 10, 6
    test_data = '/home/data/zhangzhiyuan/Salinas/salinas_corrected.mat'
    test_label = '/home/data/zhangzhiyuan/Salinas/salinas_gt.mat'
elif Target_name == 'IP':
    class_num = 16
    IR_task, R_task = 10, 6
    test_data = '/home/data/zhangzhiyuan/IndianPines/16classes/indian_pines_corrected.mat'
    test_label = '/home/data/zhangzhiyuan/IndianPines/16classes/indian_pines_gt.mat'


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

classificationMap_path = 'result'
if not os.path.exists(classificationMap_path):
    os.makedirs(classificationMap_path)




seeds = [1324, 1223, 1226, 1235, 1233, 1229, 12, 1330, 1320, 1320]  # 2 3

import scipy.sparse as sp
def normalize(mx):  # 归一化
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx

# train
for iDataSet in range(1):
    # load target domain data for training and testing
    class_list = np.arange(0, class_num).tolist()
    if Select_Method == 'Seq':
        IR_class_list = class_list[0:IR_task]
        R_class_list = class_list[IR_task:]
        print("IR_task classes: ", IR_class_list)
        print("R_task classes: ", R_class_list)
    else:
        # random.seed(12)
        # random.seed(seeds_class[iDataSet])
        random.seed(seeds[iDataSet])
        IR_class_list = random.sample(class_list, IR_task)  # list
        print("IR_task classes: ", IR_class_list)
        R_class_list = list(set(class_list) - set(IR_class_list))
        print("R_task classes: ", R_class_list)

    np.random.seed(seeds[iDataSet])
    # np.random.seed(1320)

    shot_num_per_class = TEST_LSAMPLE_NUM_PER_CLASS


    Data_Band_Scaler, GroundTruth = self_utils.load_data2(test_data, test_label)
    Taeget_alignment_set = {}

    # get train_loader and test_loader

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

        # if i in IR_class_list:
        train[i] = indices[:nb_val]
        if i in IR_class_list:
            da_train[i] = []
            for j in range(math.ceil((200 - nlabeled) / nlabeled) + 1):
                da_train[i] += indices[:nb_val]
        # test[i] = indices[nb_val:]
        # append
        if i in R_class_list:
            test_r[i] = indices[nb_val:]
        else:
            test_ir[i] = indices[nb_val:]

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

    from aug import Aug
    # start_time = time.time()
    # aug_imdb['data_1'] = Aug(aug_imdb['data_1']).transpose((0, 3, 1, 2)).copy()
    # aug_imdb['data_2'] = Aug(aug_imdb['data_2']).transpose((0, 3, 1, 2)).copy()
    # aug_time = time.time()
    # print('aug time: ', aug_time-start_time)
    # pickle.dump(aug_imdb, open(checkpoints_path + '/aug_imdb.pkl', 'wb'))
    aug_imdb = pickle.load(open(checkpoints_path + '/aug_imdb.pkl', "rb"))

    #####  get graph
    def neighbour(i_r, i_c, j_r, j_c):
        # if (i_r - 1 <= j_r) and (i_r + 1 >= j_r) and (i_c - 1 <= j_c) and (i_c + 1 >= j_c):
        if ((i_r - 1 == j_r) or (i_r + 1 == j_r)) and ((i_c - 1 == j_c) or (i_c + 1 == j_c)):
            return True
        else:
            return False

    num_nodes = aug_imdb['Row'].shape[0]
    from collections import defaultdict
    adj_lists = defaultdict(set)
    edge = []
    start_time = time.time()
    for nod_i in range(num_nodes):
        nod_r, nod_c = aug_imdb['Row'][nod_i], aug_imdb['Clo'][nod_i]
        rows = aug_imdb['Row'][nod_i+1:]
        clos = aug_imdb['Clo'][nod_i+1:]

        row_index = np.where((rows <= (nod_r+1)) & (rows >= (nod_r-1)))[0]
        clo_index = np.where((clos <= (nod_c+1)) & (clos >= (nod_c-1)))[0]
        inter = np.intersect1d(row_index, clo_index)
        print(inter)

        for nod_j in range(len(inter)):
            loc_j = (nod_i + inter[nod_j]+1)
            j_row, j_clo = aug_imdb['Row'][loc_j], aug_imdb['Clo'][loc_j]

            # j_row, j_clo = aug_imdb['Row'][nod_i + inter[nod_j]+1], aug_imdb['Clo'][nod_i + inter[nod_j]+1]
            # j_row1, j_clo1 = rows[inter[nod_j]], clos[inter[nod_j]]
            if neighbour(nod_r, nod_c, j_row, j_clo):
                adj_lists[nod_i].add(loc_j)

                # adj_lists[nod_i].add(nod_j)
                # adj_lists[nod_j].add(nod_i)
                # edge.append([nod_i, nod_j])
                # edge.append([nod_j, nod_i])
    adj_time = time.time()
    print('adj time: ', adj_time - start_time)
    print('adj_lists', adj_lists)
    import pickle
    pickle.dump(adj_lists, open(checkpoints_path + '/adj_'+str(iDataSet)+'.pkl', 'wb'))
    # adj_lists = pickle.load(open("IP_adj.pkl", "rb"))
    # print(adj)
    # savemat('./data_analyse/edge.mat', {'edge': edge, 'Row': aug_imdb['Row'], 'Clo': aug_imdb['Clo']})