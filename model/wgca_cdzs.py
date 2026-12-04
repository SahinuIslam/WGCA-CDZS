import os as _os
_sys_cfg = {}
# A bare `except Exception` silently substituting CHUNK_SIZE=256 (the T4 value)
# would run an A100 at a quarter of its chunk size with no warning, and because
# the warmup fallback equalled the real config value nothing downstream would
# look wrong. Fail loudly instead.
import config as _cfg
CFG_CHUNK_SIZE   = _cfg.CHUNK_SIZE
CFG_LAMBDA1      = _cfg.LAMBDA1     
CFG_LAMBDA2      = _cfg.LAMBDA2     
# Zero-shot cluster->class assignment protocol. getattr keeps older config.py
# copies loadable; 'hungarian' is the strict zero-shot default.
CFG_TAU = getattr(_cfg, 'SOFT_ASSIGN_TAU', 1.0)
CFG_L2_ENT = getattr(_cfg, 'LAMBDA2_ENT', _cfg.LAMBDA2)
CFG_L2_NE  = getattr(_cfg, 'LAMBDA2_NE',  _cfg.LAMBDA2)
CFG_S2_FINAL_KMEANS = getattr(_cfg, 'S2_FINAL_KMEANS', 'all_nodes')
CFG_SAGE_Q          = getattr(_cfg, 'SAGE_Q', 10)
CFG_SAGE_NUM_NEG    = getattr(_cfg, 'SAGE_NUM_NEG', 100)
CFG_RNG_FIX         = getattr(_cfg, 'RNG_FIX', 'none')
CFG_FIX_SHUFFLE     = CFG_RNG_FIX in ('p1', 'all')    # P1
CFG_FIX_SAMPLING    = CFG_RNG_FIX in ('p23', 'all')   # P2 + P3
CFG_KM_WARM         = getattr(_cfg, 'KMEANS_WARM_START', False)
_ZS_ASSIGN = getattr(_cfg, 'ZS_ASSIGN', 'hungarian')
CFG_FUSION = getattr(_cfg, 'FUSION', 'att')
CFG_FUSION_DETACH_DS = getattr(_cfg, 'FUSION_DETACH_DS', True)
CFG_FILM_BOUND = getattr(_cfg, 'FILM_BOUND', 0.5)
CFG_S2_L2_NORM = getattr(_cfg, 'S2_L2_NORM', False)
# Transformer + cond_entropy only (config.SEQ_BACKBONE / ADV_MODE are fixed
# values in this codebase). Read strictly: an older config.py fails here.
CFG_SEQ_BACKBONE = _cfg.SEQ_BACKBONE
CFG_ADV_MODE     = _cfg.ADV_MODE
CFG_F_DI_DISCRIMINATORS = tuple(_cfg.F_DI_DISCRIMINATORS)
CFG_ADV_DISCRIMINATORS  = tuple(_cfg.ADV_DISCRIMINATORS)
# v3 sequence-stage layout, read strictly (a v2 config.py fails here).
CFG_ATTN_STAGES      = int(_cfg.ATTN_STAGES)
CFG_SPE_TOKENS       = _cfg.SPE_TOKENS
CFG_SPE_LIFT_DIM     = int(_cfg.SPE_LIFT_DIM)
CFG_SPE_GROUP_TOKENS = int(_cfg.SPE_GROUP_TOKENS)
if (CFG_SEQ_BACKBONE, CFG_ADV_MODE) != ('transformer', 'cond_entropy'):
    raise ValueError(f"this codebase is Transformer + cond_entropy only, config has "
                     f"{CFG_SEQ_BACKBONE!r} + {CFG_ADV_MODE!r}")
if CFG_FUSION not in ('film', 'film_tanh', 'concat', 'att'):
    raise ValueError(f"config.FUSION must be 'film', 'film_tanh', 'concat' or 'att', got {CFG_FUSION!r}")
if _ZS_ASSIGN not in ('hungarian', 'gt_proto'):
    raise ValueError(f"config.ZS_ASSIGN must be 'hungarian' or 'gt_proto', got {_ZS_ASSIGN!r}")
'''
Graph SAGE append
'''
import math
from sklearn.utils import shuffle
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
from sklearn.neighbors import KNeighborsClassifier

import pickle
import random
import model.networks as networks
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
import scipy.io as sio
from functools import partial
from sklearn import metrics
from einops.layers.torch import Rearrange, Reduce
try:
    import torch_clustering          # imported upstream but never called
except ModuleNotFoundError:
    torch_clustering = None
from torch.utils.tensorboard import SummaryWriter


GRAD_CLIP_NORM = 5.0


def clip_opt_grad_norm_(opt, max_norm):
    for group in opt.param_groups:
        params = [p for p in group['params'] if p.grad is not None]
        if params:
            torch.nn.utils.clip_grad_norm_(params, max_norm)

from sklearn.mixture import GaussianMixture
torch.cuda.set_device(0)
import random

# ===== WGCA-CDZS ============================================================
import sys as _sys
for _p in (os.path.dirname(os.path.abspath(__file__)),
           os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
from hypersl_bridge import HSLTBridge, clamp_below_400nm
# ===========================================================================


class UnsupervisedLoss(object):
    """docstring for UnsupervisedLoss"""

    def __init__(self, adj_lists, train_nodes, device):
        super(UnsupervisedLoss, self).__init__()
        self.Q = CFG_SAGE_Q
        # Private generator for P2/P3. Seeded here and re-seeded once per
        # finetune() call; under RNG_FIX='none' it is never used.
        self.rng = random.Random(234)
        self.N_WALKS = 6
        self.WALK_LEN = 1
        self.N_WALK_LEN = 5
        self.MARGIN = 3
        self.adj_lists = adj_lists
        self.train_nodes = train_nodes
        self.device = device

        self.target_nodes = None
        self.positive_pairs = []
        self.negtive_pairs = []
        self.node_positive_pairs = {}
        self.node_negtive_pairs = {}
        self.unique_nodes_batch = []

    def get_loss_sage(self, embeddings, nodes):
        assert len(embeddings) == len(self.unique_nodes_batch)
        assert False not in [nodes[i] == self.unique_nodes_batch[i] for i in range(len(nodes))]
        node2index = {n: i for i, n in enumerate(self.unique_nodes_batch)}

        nodes_score = []
        # assert len(self.node_positive_pairs) == len(self.node_negtive_pairs)
        for node in self.node_positive_pairs:
            pps = self.node_positive_pairs[node]
            nps = self.node_negtive_pairs[node]
            if len(pps) == 0 or len(nps) == 0:
                continue

            # Q * Exception(negative score)
            indexs = [list(x) for x in zip(*nps)]
            node_indexs = [node2index[x] for x in indexs[0]]
            neighb_indexs = [node2index[x] for x in indexs[1]]
            neg_score = F.cosine_similarity(embeddings[node_indexs], embeddings[neighb_indexs])
            neg_score = self.Q * torch.mean(torch.log(torch.sigmoid(-neg_score)), 0)
            # print(neg_score)

            # multiple positive score
            indexs = [list(x) for x in zip(*pps)]
            node_indexs = [node2index[x] for x in indexs[0]]
            neighb_indexs = [node2index[x] for x in indexs[1]]
            pos_score = F.cosine_similarity(embeddings[node_indexs], embeddings[neighb_indexs])
            pos_score = torch.log(torch.sigmoid(pos_score))
            # print(pos_score)

            nodes_score.append(torch.mean(- pos_score - neg_score).view(1, -1))

        loss = torch.mean(torch.cat(nodes_score, 0))

        return loss

    def get_loss_margin(self, embeddings, nodes):
        assert len(embeddings) == len(self.unique_nodes_batch)
        assert False not in [nodes[i] == self.unique_nodes_batch[i] for i in range(len(nodes))]
        node2index = {n: i for i, n in enumerate(self.unique_nodes_batch)}

        nodes_score = []
        assert len(self.node_positive_pairs) == len(self.node_negtive_pairs)
        for node in self.node_positive_pairs:
            pps = self.node_positive_pairs[node]
            nps = self.node_negtive_pairs[node]
            if len(pps) == 0 or len(nps) == 0:
                continue

            indexs = [list(x) for x in zip(*pps)]
            node_indexs = [node2index[x] for x in indexs[0]]
            neighb_indexs = [node2index[x] for x in indexs[1]]
            pos_score = F.cosine_similarity(embeddings[node_indexs], embeddings[neighb_indexs])
            pos_score, _ = torch.min(torch.log(torch.sigmoid(pos_score)), 0)

            indexs = [list(x) for x in zip(*nps)]
            node_indexs = [node2index[x] for x in indexs[0]]
            neighb_indexs = [node2index[x] for x in indexs[1]]
            neg_score = F.cosine_similarity(embeddings[node_indexs], embeddings[neighb_indexs])
            neg_score, _ = torch.max(torch.log(torch.sigmoid(neg_score)), 0)

            nodes_score.append(
                torch.max(torch.tensor(0.0).to(self.device), neg_score - pos_score + self.MARGIN).view(1, -1))
        # nodes_score.append((-pos_score - neg_score).view(1,-1))

        loss = torch.mean(torch.cat(nodes_score, 0), 0)

        # loss = -torch.log(torch.sigmoid(pos_score))-4*torch.log(torch.sigmoid(-neg_score))

        return loss

    def extend_nodes(self, nodes, num_neg=6):
        self.positive_pairs = []
        self.node_positive_pairs = {}
        self.negtive_pairs = []
        self.node_negtive_pairs = {}

        self.target_nodes = nodes
        self.get_positive_nodes(nodes)
        # print(self.positive_pairs)
        self.get_negtive_nodes(nodes, num_neg)
        # print(self.negtive_pairs)
        self.unique_nodes_batch = list(
            set([i for x in self.positive_pairs for i in x]) | set([i for x in self.negtive_pairs for i in x]))
        assert set(self.target_nodes) < set(self.unique_nodes_batch)
        return self.unique_nodes_batch

    def get_positive_nodes(self, nodes):
        return self._run_random_walks(nodes)

    def get_negtive_nodes(self, nodes, num_neg):
        for node in nodes:
            neighbors = set([node])
            frontier = set([node])
            for i in range(self.N_WALK_LEN):
                current = set()
                for outer in frontier:
                    current |= self.adj_lists[int(outer)]
                frontier = current - neighbors
                neighbors |= current
            far_nodes = set(self.train_nodes) - neighbors
            # FIX B5 (py3.12): random.sample() rejects sets. sorted(), not list():
            # set order is nondeterministic, which would defeat the seed below.
            far_nodes = sorted(far_nodes)
            if CFG_FIX_SAMPLING:
                # P3 fixed: draw from a generator that advances, so an anchor's
                # negatives differ between steps and epochs.
                neg_samples = (self.rng.sample(far_nodes, num_neg)
                               if num_neg < len(far_nodes) else far_nodes)
            else:
                random.seed(123)                      # upstream: frozen sample
                neg_samples = random.sample(far_nodes, num_neg) if num_neg < len(far_nodes) else far_nodes
            self.negtive_pairs.extend([(node, neg_node) for neg_node in neg_samples])
            self.node_negtive_pairs[node] = [(node, neg_node) for neg_node in neg_samples]
        return self.negtive_pairs

    def _run_random_walks(self, nodes):
        for node in nodes:
            if len(self.adj_lists[int(node)]) == 0:
                continue
            cur_pairs = []
            for i in range(self.N_WALKS):
                curr_node = node
                for j in range(self.WALK_LEN):
                    neighs = self.adj_lists[int(curr_node)]
                    if CFG_FIX_SAMPLING:
                        # P2 fixed: sorted() for a deterministic candidate order,
                        # then a generator that advances, so the N_WALKS walks
                        # from a node reach different neighbours.
                        next_node = self.rng.choice(sorted(neighs))
                    else:
                        random.seed(234)              # upstream: same neighbour every walk
                        next_node = random.choice(list(neighs))
                    # self co-occurrences are useless
                    if next_node != node and next_node in self.train_nodes:
                        self.positive_pairs.append((node, next_node))
                        cur_pairs.append((node, next_node))
                    curr_node = next_node

            self.node_positive_pairs[node] = cur_pairs
        return self.positive_pairs

class SageLayer(nn.Module):
    """
    Encodes a node's using 'convolutional' GraphSage approach
    """

    def __init__(self, input_size, out_size, gcn=False):
        super(SageLayer, self).__init__()

        self.input_size = input_size
        self.out_size = out_size

        self.gcn = gcn
        self.weight = nn.Parameter(torch.FloatTensor(out_size, self.input_size if self.gcn else 2 * self.input_size))

        self.init_params()

    def init_params(self):
        for param in self.parameters():
            nn.init.xavier_uniform_(param)

    def forward(self, self_feats, aggregate_feats, neighs=None):
        """
        Generates embeddings for a batch of nodes.

        nodes	 -- list of nodes
        """
        if not self.gcn:
            combined = torch.cat([self_feats, aggregate_feats], dim=1)
        else:
            combined = aggregate_feats
        combined = F.relu(self.weight.mm(combined.t())).t()
        return combined

class GraphSage(nn.Module):
    """docstring for GraphSage"""

    def __init__(self, num_layers, input_size, out_size, raw_features, adj_lists, device, raw_agu1_features=None, raw_aug2_features=None, gcn=False, agg_func='MEAN'):
        super(GraphSage, self).__init__()

        self.input_size = input_size
        self.out_size = out_size
        self.num_layers = num_layers
        self.gcn = gcn
        self.device = device
        self.agg_func = agg_func

        self.raw_features = raw_features
        self.raw_agu1_features = raw_agu1_features
        self.raw_aug2_features = raw_aug2_features
        self.adj_lists = adj_lists

        for index in range(1, num_layers + 1):
            layer_size = out_size if index != 1 else input_size
            setattr(self, 'sage_layer' + str(index), SageLayer(layer_size, out_size, gcn=self.gcn))

    def forward(self, nodes_batch):
        """
        Generates embeddings for a batch of nodes.
        nodes_batch	-- batch of nodes to learn the embeddings
        """
        lower_layer_nodes = list(nodes_batch)
        nodes_batch_layers = [(lower_layer_nodes,)]
        # self.dc.logger.info('get_unique_neighs.')
        for i in range(self.num_layers):
            lower_samp_neighs, lower_layer_nodes_dict, lower_layer_nodes = self._get_unique_neighs_list(
                lower_layer_nodes)
            nodes_batch_layers.insert(0, (lower_layer_nodes, lower_samp_neighs, lower_layer_nodes_dict))

        assert len(nodes_batch_layers) == self.num_layers + 1

        pre_hidden_embs = self.raw_features
        for index in range(1, self.num_layers + 1):
            nb = nodes_batch_layers[index][0]
            pre_neighs = nodes_batch_layers[index - 1]
            # self.dc.logger.info('aggregate_feats.')
            aggregate_feats = self.aggregate(nb, pre_hidden_embs, pre_neighs)
            sage_layer = getattr(self, 'sage_layer' + str(index))
            if index > 1:
                nb = self._nodes_map(nb, pre_hidden_embs, pre_neighs)
            # self.dc.logger.info('sage_layer.')
            cur_hidden_embs = sage_layer(self_feats=pre_hidden_embs[nb],
                                         aggregate_feats=aggregate_feats)
            pre_hidden_embs = cur_hidden_embs

        return pre_hidden_embs

    def forward_aug1(self, nodes_batch):
        """
        Generates embeddings for a batch of nodes.
        nodes_batch	-- batch of nodes to learn the embeddings
        """
        lower_layer_nodes = list(nodes_batch)
        nodes_batch_layers = [(lower_layer_nodes,)]
        # self.dc.logger.info('get_unique_neighs.')
        for i in range(self.num_layers):
            lower_samp_neighs, lower_layer_nodes_dict, lower_layer_nodes = self._get_unique_neighs_list(
                lower_layer_nodes)
            nodes_batch_layers.insert(0, (lower_layer_nodes, lower_samp_neighs, lower_layer_nodes_dict))

        assert len(nodes_batch_layers) == self.num_layers + 1

        pre_hidden_embs = self.raw_agu1_features
        for index in range(1, self.num_layers + 1):
            nb = nodes_batch_layers[index][0]
            pre_neighs = nodes_batch_layers[index - 1]
            # self.dc.logger.info('aggregate_feats.')
            aggregate_feats = self.aggregate(nb, pre_hidden_embs, pre_neighs)
            sage_layer = getattr(self, 'sage_layer' + str(index))
            if index > 1:
                nb = self._nodes_map(nb, pre_hidden_embs, pre_neighs)
            # self.dc.logger.info('sage_layer.')
            cur_hidden_embs = sage_layer(self_feats=pre_hidden_embs[nb],
                                         aggregate_feats=aggregate_feats)
            pre_hidden_embs = cur_hidden_embs

        return pre_hidden_embs

    def forward_aug2(self, nodes_batch):
        """
        Generates embeddings for a batch of nodes.
        nodes_batch	-- batch of nodes to learn the embeddings
        """
        lower_layer_nodes = list(nodes_batch)
        nodes_batch_layers = [(lower_layer_nodes,)]
        # self.dc.logger.info('get_unique_neighs.')
        for i in range(self.num_layers):
            lower_samp_neighs, lower_layer_nodes_dict, lower_layer_nodes = self._get_unique_neighs_list(
                lower_layer_nodes)
            nodes_batch_layers.insert(0, (lower_layer_nodes, lower_samp_neighs, lower_layer_nodes_dict))

        assert len(nodes_batch_layers) == self.num_layers + 1

        pre_hidden_embs = self.raw_aug2_features
        for index in range(1, self.num_layers + 1):
            nb = nodes_batch_layers[index][0]
            pre_neighs = nodes_batch_layers[index - 1]
            # self.dc.logger.info('aggregate_feats.')
            aggregate_feats = self.aggregate(nb, pre_hidden_embs, pre_neighs)
            sage_layer = getattr(self, 'sage_layer' + str(index))
            if index > 1:
                nb = self._nodes_map(nb, pre_hidden_embs, pre_neighs)
            # self.dc.logger.info('sage_layer.')
            cur_hidden_embs = sage_layer(self_feats=pre_hidden_embs[nb],
                                         aggregate_feats=aggregate_feats)
            pre_hidden_embs = cur_hidden_embs

        return pre_hidden_embs

    def _nodes_map(self, nodes, hidden_embs, neighs):
        layer_nodes, samp_neighs, layer_nodes_dict = neighs
        assert len(samp_neighs) == len(nodes)
        index = [layer_nodes_dict[x] for x in nodes]
        return index

    def _get_unique_neighs_list(self, nodes, num_sample=10):
        _set = set
        to_neighs = [self.adj_lists[int(node)] for node in nodes]
        if not num_sample is None:
            random.seed(345)
            _sample = random.sample
            samp_neighs = [_set(_sample(to_neigh, num_sample)) if len(to_neigh) >= num_sample else to_neigh for to_neigh
                           in to_neighs]
        else:
            samp_neighs = to_neighs
        samp_neighs = [samp_neigh | set([nodes[i]]) for i, samp_neigh in enumerate(samp_neighs)]
        _unique_nodes_list = list(set.union(*samp_neighs))
        i = list(range(len(_unique_nodes_list)))
        unique_nodes = dict(list(zip(_unique_nodes_list, i)))
        return samp_neighs, unique_nodes, _unique_nodes_list

    def aggregate(self, nodes, pre_hidden_embs, pre_neighs, num_sample=10):
        unique_nodes_list, samp_neighs, unique_nodes = pre_neighs

        assert len(nodes) == len(samp_neighs)
        indicator = [(nodes[i] in samp_neighs[i]) for i in range(len(samp_neighs))]
        assert (False not in indicator)
        if not self.gcn:
            samp_neighs = [(samp_neighs[i] - set([nodes[i]])) for i in range(len(samp_neighs))]
        # self.dc.logger.info('2')
        if len(pre_hidden_embs) == len(unique_nodes):
            embed_matrix = pre_hidden_embs
        else:
            embed_matrix = pre_hidden_embs[torch.LongTensor(unique_nodes_list)]
        # self.dc.logger.info('3')
        mask = torch.zeros(len(samp_neighs), len(unique_nodes))
        column_indices = [unique_nodes[n] for samp_neigh in samp_neighs for n in samp_neigh]
        row_indices = [i for i in range(len(samp_neighs)) for j in range(len(samp_neighs[i]))]
        mask[row_indices, column_indices] = 1
        # self.dc.logger.info('4')

        if self.agg_func == 'MEAN':
            num_neigh = mask.sum(1, keepdim=True)
            # Isolated nodes have an empty neighbour set once self is removed
            # for gcn=False, so num_neigh is 0 and the row is 0/0 -> NaN. One
            # NaN row poisons every parameter via clip_grad_norm_, which does
            # not guard against NaN. Clamping gives them a zero aggregate;
            # self_feats is still concatenated in SageLayer.forward.
            mask = mask.div(num_neigh.clamp(min=1)).to(embed_matrix.device)
            aggregate_feats = mask.mm(embed_matrix)

        elif self.agg_func == 'MAX':
            # print(mask)
            indexs = [x.nonzero() for x in mask == 1]
            aggregate_feats = []
            # self.dc.logger.info('5')
            for feat in [embed_matrix[x.squeeze()] for x in indexs]:
                if len(feat.size()) == 1:
                    aggregate_feats.append(feat.view(1, -1))
                else:
                    aggregate_feats.append(torch.max(feat, 0)[0].view(1, -1))
            aggregate_feats = torch.cat(aggregate_feats, 0)

        # self.dc.logger.info('6')

        return aggregate_feats

###################################################################################
class Mapping(nn.Module):
    def __init__(self, in_dimension, out_dimension, init_weights=True):
        super(Mapping, self).__init__()
        self.preconv = nn.Conv2d(in_dimension, out_dimension, 1, 1, bias=False)
        self.preconv_bn = nn.BatchNorm2d(out_dimension)
        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        x = self.preconv(x)
        x = self.preconv_bn(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

# MLP
class PreNormResidual(nn.Module):
    def __init__(self, dim, fn, residual=True):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)
        self.residual = residual

    def forward(self, x):
        out = self.fn(self.norm(x))
        return out + x if self.residual else out

def FeedForward(dim, expansion_factor = 4, dropout = 0., dense = nn.Linear):
    inner_dim = int(dim * expansion_factor)
    return nn.Sequential(
        dense(dim, inner_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        dense(inner_dim, dim),
        nn.Dropout(dropout)
    )
class MLP_Block(nn.Module):
    def __init__(self, dim, depth, residual=True):
        super(MLP_Block, self).__init__()
        self.residual = residual
        self.dim = dim
        self.depth = depth
        self.chan_first, self.chan_last = partial(nn.Conv1d, kernel_size=1), nn.Linear
        self.num_patches = 81
        self.expansion_factor = 4
        self.expansion_factor_token = 2

        # self.lin1 = nn.Linear((1 ** 2) * 100, dim)
        self.block = nn.Sequential(
            # Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=1, p2=1),

            nn.Linear((1 ** 2) * self.dim, self.dim),
            *[nn.Sequential(
                PreNormResidual(self.dim, FeedForward(self.num_patches, self.expansion_factor, 0., self.chan_first),
                                residual=self.residual),
                PreNormResidual(self.dim, FeedForward(128, self.expansion_factor_token, 0., self.chan_last),
                                residual=self.residual)
            ) for _ in range(self.depth)],
            nn.LayerNorm(self.dim),
            Reduce('b n c -> b c', 'mean'),
            nn.Linear(self.dim, self.dim),
            Rearrange('b (c p1 p2) -> b c p1 p2', p1=1, p2=1)
        )
    def forward(self, x):
        return self.block(x)

class MLP_Mapping_Block(nn.Module):
    def __init__(self, dim, depth, channel):
        super(MLP_Mapping_Block, self).__init__()
        self.dim = dim
        self.depth = depth
        self.chan_first, self.chan_last = partial(nn.Conv1d, kernel_size=1), nn.Linear
        self.channel = channel
        self.num_patches = 81
        self.expansion_factor = 2
        self.expansion_factor_token = 2

        self.block = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=1, p2=1),
            # Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=1, p2=1),
            nn.Linear((1 ** 2) * self.channel, self.dim),
            *[nn.Sequential(
                PreNormResidual(self.dim, FeedForward(self.num_patches, self.expansion_factor, 0., self.chan_first)),
                PreNormResidual(self.dim, FeedForward(self.dim, self.expansion_factor_token, 0., self.chan_last))
            ) for _ in range(self.depth)],
            nn.LayerNorm(self.dim),
            # Reduce('b n c -> b c', 'mean'),
            # nn.Linear(self.dim, self.dim),
            # Rearrange('b (c p1 p2) -> b c p1 p2', p1=1, p2=1)
        )
    def forward(self, x):
        return self.block(x)
###################



class ZSDAModel():
    def __init__(self, tar, IR_task, R_task, IR_list, R_list, T_r_data, T_r_labels, adj_lists,
                 path=None):
        self.gpu_ids = [0]   # FIX B2
        self.patchsize = 9
        self.rt_class = R_task
        self.irt_class = IR_task
        self.rt_list = R_list
        self.irt_list = IR_list
        self.lr = 0.0002  # Initial learning rate for adam optimizer
        self.beta1 = 0.5  # Momentum term of adam
        self.lr_policy = 'step'
        self.tardet = tar
        self.n_epochs = 10000
        self.epoch = 0
        # f_di discriminators: D_R and D_IR (cond_entropy). Same list, same
        # order as the earlier builds, so checkpoint file names are unchanged.
        self.adv_mode = CFG_ADV_MODE
        self.adv_d_names = list(CFG_F_DI_DISCRIMINATORS)
        self.model_names = (['bridge', 'G_D', 'G_T', 'D_D'] + self.adv_d_names
                            + ['FS', 'C_R', 'C_IR', 'projector'])
        # Scene-level evaluation cache; see build_scene_cache(). Absent by
        # default so any caller that never builds it (Stage 2, preflight) keeps
        # the original encode_patches path.
        self._scene_emb = None
        self._scene_half = 4
        self._eval_rc = None
        self.device = torch.device('cuda:{}'.format(self.gpu_ids[0]))

        self.chan_first, self.chan_last = partial(nn.Conv1d, kernel_size=1), nn.Linear
        self.rt_s_proto = torch.zeros([self.rt_class, 128])
        self.rt_t_proto = torch.zeros([self.rt_class, 128])
        self.rt_s2t_list = torch.zeros([self.rt_class, ])
        self.sim_matrix = torch.zeros([self.rt_class, self.rt_class])
        self.T_r_data = torch.tensor(T_r_data).to(self.device)
        self.T_r_labels = torch.tensor(T_r_labels).to(self.device)

        # finetune
        self.T = 0.007
        self.num_cluster = R_task
        self.best_rt_acc = 0.0
        self.warmup = False
        self.in_dim = 128
        self.fea_dim = 128
        self.mixup_alpha = 1.0
        self.scale1 = 0.
        self.scale2 = 1.
        self.temp = 0.25
        self.num_samples = 128
        # FIX B7: netSAGE is GraphSage(..., 128, 64, ...) -> 64-wide embeddings,
        # so q_mix is (N,64) and proto must transpose to (64,num_cluster).
        # Upstream used R_task for the FEATURE dim; with R_task=6 that yields a
        # (6,6) tensor which transposes into another square matrix and only
        # fails at the mm(). If netSAGE's output width changes, change this too.
        self.prototypes = torch.randn(self.num_cluster, 64)
        self.prototypes = F.normalize(self.prototypes, dim=1)
        self.confidences = []
        self.context_assignments = torch.zeros([128*6, R_task])
        self.fintuning_test_features = []
        self.fintuning_features = []
        self.fintuning_clean_labels = []

        channel = 100
        Embedding = 0
        if self.tardet == 'UP':
            channel = 103
            Embedding = 0
        elif self.tardet == 'PC':
            channel = 102
            Embedding = 0
        elif self.tardet == 'SA':
            channel = 204
            Embedding = 21162
        elif self.tardet == 'IP':
            channel = 200
            Embedding = 3297
        elif self.tardet == 'Ho':
            channel = 144
            Embedding = 3297
        elif self.tardet == 'Ut':
            channel = 432
            Embedding = 3297
        elif self.tardet == 'MS':
            channel = 44
            Embedding = 3297

        # Graph SAGE set
        self.GCN_layers = 5
        self.feat_data = None
        self.features = nn.Embedding(Embedding, 128)
        self.adj_lists = adj_lists
        # self.features.weight = nn.Parameter(torch.FloatTensor(self.feat_data), requires_grad=False)
        #################

        log_path = './log/all_loss'
        if not os.path.exists(log_path):
            os.makedirs(log_path)
        self.writer = SummaryWriter(log_path)

        # mapping layer

        # self.nettarget_mapping = networks.init_net(Mapping(channel, 100), gpu_ids=self.gpu_ids)  # PU 103  PC:102 sa: 204 IP:200
        # self.netsource_mapping = networks.init_net(Mapping(128, 100), gpu_ids=self.gpu_ids)  # chikusei 128

        # ===== WGCA-CDZS: one shared bridge replaces both mappings =====
        # Upstream needed two MLP_Mapping_Block instances only because a Linear
        # cannot take two different fixed band counts. HyperSL is wavelength-
        # grounded, so one module handles both domains.
        #   attr name `netbridge` -> save/load/_get_opts use getattr(self,'net'+n)
        #   hypersl_dim=256/depth=8/heads=8 -> the 'small' preset, which is what
        #     10_base_mask95_checkpoint.pt actually contains despite its name
        #   m_dim=128, 9x9 patch -> MLP_Block hardcodes FeedForward(128,...)
        #     and num_patches=81; these are constraints, not preferences
        #   freeze_encoder=True -> LOAD-BEARING. requires_grad=False on every
        #     encoder param + raw patches needing no grad means the autograd
        #     graph starts at self.proj: the encoder stores NO activations.

        self.netbridge = HSLTBridge(
            hypersl_dim=256, m_dim=128,
            encoder_depth=8, num_heads=8, max_band=500,
            num_stages=CFG_ATTN_STAGES, token_num=CFG_SPE_GROUP_TOKENS, group_num=4,
            use_residual=True, use_att=True,
            chunk_size=CFG_CHUNK_SIZE,  # exact: HyperSL is per-pixel, encoder in eval()
            attn_heads=getattr(_cfg, 'ATTN_HEADS', 4),   
            attn_ff_mult=getattr(_cfg, 'ATTN_FF_MULT', 2),
            attn_pos=getattr(_cfg, 'ATTN_POS_EMB', True),
            spe_tokens=CFG_SPE_TOKENS, spe_lift_dim=CFG_SPE_LIFT_DIM,
        ).to(self.device)
        _n_seq = sum(p.numel() for p in self.netbridge.mamba.parameters())
        print(f'[backbone] {CFG_SEQ_BACKBONE}: {_cfg.bridge_desc()}, {_n_seq:,} params')

        # REAL per-band centre wavelengths only, read from the calibrated .npy
        # files through config (validated there: count, units, range). They
        # are installed here, at construction, so there is no window in which
        # the model holds any other grid -- the linear placeholders that used
        # to sit here are gone, along with the target->placeholder-key table
        # (which had no KSC entry and so could not construct a KSC model).
        self._wave_source = None
        self._wave_target = None
        self.set_wavelengths(source=_cfg.source_wavelengths(),
                             target=_cfg.target_wavelengths(tar))
        # =====================================================================

        # feature encoder  G_d  and  G_c
        avgPool = False
        # self.netG_D = networks.init_net(networks.FeatureExtractor(input_nc=100, output_nc=256, avgPool=avgPool),
        #                                 gpu_ids=self.gpu_ids)
        # self.netG_T = networks.init_net(networks.FeatureExtractor(input_nc=100, output_nc=256, avgPool=avgPool),
        #                                 gpu_ids=self.gpu_ids)
        # netG_D -> f_ci, domain-SPECIFIC: residual kept.
        # netG_T -> f_di, domain-INVARIANT: residual skipped, so the identity
        # path cannot carry sensor information straight through.
        self.netG_D = networks.init_net(MLP_Block(128, 2, residual=True)).to(self.device)
        self.netG_T = networks.init_net(MLP_Block(128, 2, residual=False)).to(self.device)

        # feature_size = 128 * (round(round(self.patchsize / 2) / 2)) ** 2
        # nc = 128
        # feature_size = 256*16
        feature_size = 128
        # nc = 256
        nc = 128
        resnet = False

        self.GRL = networks.init_net(networks.GRL())
                # ===== class-conditional adversarial alignment =======================
        # netD_D stays UNCONDITIONAL and serves the f_ci branch only: that branch
        # asks "does f_ci carry domain identity", which is class-independent.
        # The f_di branch is conditioned on the model's own predicted class, so
        # alignment matches per-class structure rather than only the marginals.
        # Two heads because netC_R / netC_IR emit different class counts.
        # cond_entropy: the one-hot is on from step 1 and each sample's BCE is
        # weighted by w = 1 - H(p)/log K (see _f_di_adversary).
        self.netD_R = networks.init_net(
            networks.Discriminator(input_nc=feature_size + self.rt_class, resnet=resnet),
            gpu_ids=self.gpu_ids).to(self.device)
        self.netD_IR = networks.init_net(
            networks.Discriminator(input_nc=feature_size + self.irt_class, resnet=resnet),
            gpu_ids=self.gpu_ids).to(self.device)
        # The weight normalises the entropy by log(K), which is 0 for K = 1.
        assert min(self.rt_class, self.irt_class) >= 2, (self.rt_class, self.irt_class)
        # Running sums of the weights, read and reset by pop_adv_stats().
        self._adv_w_sum, self._adv_w_n = {}, {}
        self.global_step = 0      # step counter (logging / resume only)
        # =====================================================================
        self.netD_D = networks.init_net(networks.Discriminator(input_nc=feature_size, resnet=resnet),
                                        gpu_ids=self.gpu_ids)
        self.netC_R = networks.init_net(
            networks.Classifier(input_nc=feature_size, output_nc=self.rt_class, resnet=resnet), gpu_ids=self.gpu_ids)
        self.netC_IR = networks.init_net(
            networks.Classifier(input_nc=feature_size, output_nc=self.irt_class, resnet=resnet), gpu_ids=self.gpu_ids)
        self.pool = networks.init_net(nn.AdaptiveAvgPool2d(1), gpu_ids=self.gpu_ids)

        self.fs_loss_coeff = {'irt_s': 1, 'irt_t': 1, 'rt_s': 2}
        self.cls_loss_coeff = {'irt_s': 0, 'irt_t': 0, 'rt_s': 2}

        # self.netFS = networks.init_net(networks.FeatureShifter_Att_FC(input_nc=nc), gpu_ids=self.gpu_ids)
        if CFG_FUSION == 'concat':
            self.netFS = networks.init_net(
                networks.FeatureShifter_Concat(input_nc=nc, detach_ds=CFG_FUSION_DETACH_DS),
                gpu_ids=self.gpu_ids)
            _fs = self.netFS.module if hasattr(self.netFS, 'module') else self.netFS
            _fs.reset_identity()
        elif CFG_FUSION in ('film', 'film_tanh'):
            self.netFS = networks.init_net(
                networks.FeatureShifter_FiLM(
                    input_nc=nc, detach_ds=CFG_FUSION_DETACH_DS,
                    bound=CFG_FILM_BOUND if CFG_FUSION == 'film_tanh' else None),
                gpu_ids=self.gpu_ids)
            # init_net re-initialises every Linear; restore the identity start
            # (fused == f_di) so training begins from the current behaviour.
            _fs = self.netFS.module if hasattr(self.netFS, 'module') else self.netFS
            _fs.reset_identity()
        else:
            self.netFS = networks.init_net(networks.FeatureShifter_Att(input_nc=nc), gpu_ids=self.gpu_ids)
        print(f'[fusion] netFS = {CFG_FUSION}'
              + (f' (detach_ds={CFG_FUSION_DETACH_DS})' if CFG_FUSION != 'att' else '')
              + (f' bound={CFG_FILM_BOUND}' if CFG_FUSION == 'film_tanh' else ''))

        self.netprojector = networks.init_net(
            networks.Projector(input_cn=feature_size, output_cn=self.rt_class), gpu_ids=self.gpu_ids)
            # networks.Classifier(input_nc=feature_size, output_nc=self.rt_class, resnet=resnet), gpu_ids=self.gpu_ids)

        self.optG_T = torch.optim.Adam(self.netG_T.parameters(), lr=self.lr, betas=(self.beta1, 0.999))
        self.optG_D = torch.optim.Adam(self.netG_D.parameters(), lr=self.lr, betas=(self.beta1, 0.999))
        self.optD_D = torch.optim.Adam(self.netD_D.parameters(), lr=self.lr, betas=(self.beta1, 0.999))
        self.optD_R = torch.optim.Adam(self.netD_R.parameters(), lr=self.lr, betas=(self.beta1, 0.999))
        self.optD_IR = torch.optim.Adam(self.netD_IR.parameters(), lr=self.lr, betas=(self.beta1, 0.999))
        self.optC_R = torch.optim.Adam(self.netC_R.parameters(), lr=self.lr, betas=(self.beta1, 0.999))
        self.optC_IR = torch.optim.Adam(self.netC_IR.parameters(), lr=self.lr, betas=(self.beta1, 0.999))
        self.optFS = torch.optim.Adam(self.netFS.parameters(), lr=self.lr, betas=(self.beta1, 0.999))

        # ===== BUG 1 FIX =====================================================
        # Upstream: optsource_mapping = Adam(netG_T.parameters())
        #           opttarget_mapping = Adam(netG_D.parameters())
        # Both pointed at the wrong module: neither mapping layer was ever
        # updated by any optimizer, and G_T/G_D were stepped twice per phase.
        self.optbridge = torch.optim.Adam(
            [p for p in self.netbridge.parameters() if p.requires_grad],
            lr=self.lr, betas=(self.beta1, 0.999))
        # =====================================================================
        self.optprojector = torch.optim.Adam(self.netprojector.parameters(), lr=self.lr, betas=(self.beta1, 0.999))

        self.optimizers = self._get_opts(self.model_names)
        self.schedulers = [networks.get_scheduler(optimizer, 'step') for optimizer in self.optimizers]


        self.criterion_xent = nn.CrossEntropyLoss(reduction="mean").to(self.device)
        self.criterion_adv = nn.BCEWithLogitsLoss().to(self.device)

        self.losses = {}
        self.counts = {}

        from .utils.infonce import InstanceLoss
        self.loss = InstanceLoss(0.25)

        # self.save_dir = os.path.join(cfg.checkpoints_dir, cfg.name)
        self.save_dir = path #'./ckpt_GCC/IP'
        # if not os.path.exists(self.save_dir):
        #     os.makedirs(self.save_dir)


    # def init_Graph(self):
    #     self.features.weight = nn.Parameter(torch.FloatTensor(self.feat_data), requires_grad=False)
    #     agg1 = MeanAggregator(self.features, cuda=True)
    #     enc1 = Encoder(self.features, 128, 128, self.adj_lists, agg1, gcn=True, cuda=False)
    #     agg2 = MeanAggregator(lambda nodes: enc1(nodes).t(), cuda=False)
    #     enc2 = Encoder(lambda nodes: enc1(nodes).t(), enc1.embed_dim, 128, self.adj_lists, agg2,
    #                    base_model=enc1, gcn=True, cuda=False)
    #     enc1.num_samples = 5
    #     enc2.num_samples = 5
    #
    #     self.netgraphsage = SupervisedGraphSage(2, enc2)
    #     self.optC_R = torch.optim.Adam(self.netgraphsage.parameters(), lr=self.lr, betas=(self.beta1, 0.999))




    def set_hyper_input(self, irt_s, irt_s_lab, irt_t, irt_t_lab, rt_s, rt_s_lab):
        self.x = {'irt_s': irt_s.to(self.device),
                  'irt_t': irt_t.to(self.device),
                  'rt_s': rt_s.to(self.device)}
        self.y = {'irt_s': irt_s_lab.to(self.device),
                  'irt_t': irt_t_lab.to(self.device),
                  'rt_s': rt_s_lab.to(self.device)}
        self._x_is_preencoded = False

    # ---- Patch embedding cache -----------------------------------------------
    # The frozen HyperSL encoder produces the same output for the same patch
    # every time it is called. With 10 000 episodes and ~200 patches per class,
    # each source/target patch is re-encoded through the full transformer stack
    # ~1 000 times on average. build_patch_cache() encodes every patch exactly
    # once and stores the result as a (B, 9, 9, hypersl_dim) fp16 tensor on CPU.
    # sample_cached_episode() replaces the Task→DataLoader→set_hyper_input path
    # with a direct cache lookup and GPU transfer, eliminating ~95 % of encoder
    # compute from the hot path. Gradient flow is unchanged: forward_from_
   

    def build_patch_cache(self, src_dict, tgt_dict, verbose=True):
        """
        Pre-encode every patch in src_dict and tgt_dict through the frozen
        HyperSL encoder. Must be called after set_wavelengths() and
        load_hypersl_checkpoint().

        src_dict : class_key -> list of (C_src, 9, 9) numpy arrays or Tensors
        tgt_dict : class_key -> list of (C_tgt, 9, 9) numpy arrays or Tensors
        Stored as CPU fp16 to keep RAM well below 1 GB.
        """
        def _encode_dict(data_dict, wave, label):
            cache = {}
            n_cls = len(data_dict)
            cs = self.netbridge.chunk_size or 256
            for i, (cls, patches) in enumerate(data_dict.items()):
                x = torch.stack([
                    p if isinstance(p, torch.Tensor) else torch.from_numpy(np.array(p))
                    for p in patches
                ], dim=0).float()                             # (N, C, 9, 9)
                results = []
                with torch.no_grad():
                    for start in range(0, x.shape[0], cs):
                        xc = x[start:start + cs].to(self.device)
                        # encode_patches: (B,C,P,P) -> (B,P,P,hypersl_dim)
                        results.append(
                            self.netbridge.encode_patches(xc, wave).cpu().half())
                cache[cls] = torch.cat(results, dim=0)       # (N,9,9,D) fp16 CPU
                if verbose:
                    print(f'\r  [{label}] {i + 1}/{n_cls} classes cached', end='', flush=True)
            if verbose:
                print()
            return cache

        if verbose:
            print('[cache] encoding source patches through frozen HyperSL...')
        self._src_cache = _encode_dict(src_dict, self._wave_source, 'src')
        if verbose:
            print('[cache] encoding target patches through frozen HyperSL...')
        self._tgt_cache = _encode_dict(tgt_dict, self._wave_target, 'tgt')
        self._cache_ready = True
        if verbose:
            src_mb = sum(v.numel() * 2 for v in self._src_cache.values()) / 1e6
            tgt_mb = sum(v.numel() * 2 for v in self._tgt_cache.values()) / 1e6
            print(f'[cache] ready  src {src_mb:.0f} MB  tgt {tgt_mb:.0f} MB  '
                  f'(fp16, CPU)')

    # ==================================================================
    # SCENE-LEVEL EVALUATION CACHE
    # ==================================================================
    # test() ran the frozen encoder over all 10,199 target test patches every
    # TEST_EVERY episodes -- 826,119 pixel-spectra per call, 101 calls per
    # seed, ~98% of Stage 1 FLOPs. Those patches are 9x9 stride-1 windows over
    # ONE 153x153 padded scene, so each pixel was being re-encoded ~81 times
    # per call and ~8,181 times per seed.
    #
    # Encoding the scene once costs 23,409 spectra (35x less than a SINGLE
    # test call) and 12 MB fp16. The scene's pixels do not depend on the seed
    # -- only which pixels land in the IR/R split does -- so one encoding
    # serves all 10 seeds.
    #
    # Scope is deliberately the two hot sites in test() (the R and IR test
    # loops). The gt_proto branch uses _wave_source, Stage 2 uses augmented
    # patch pools that are not windows of this scene, and the getRTfeas /
    # extract_features sites are Stage-2-only. None of them are covered, so no
    # mixed-wavelength case can reach this cache.
    def build_scene_cache(self, padded_cube_hwc, half=4, verbose=True):
        """
        padded_cube_hwc : (H_pad, W_pad, C_tgt) the SAME array test patches are
                          cut from -- i.e. run_stage1's `data`, which is
                          flip(Data_Band_Scaler) sliced by HalfWidth. Row/Column
                          index directly into it.

        Encoded with _wave_target, which is the wavelength both covered sites
        use, so the cache needs no wavelength key.
        """
        if getattr(self, '_wave_target', None) is None:
            raise RuntimeError('call set_wavelengths() before build_scene_cache()')
        if verbose:
            print('[scene] encoding target scene once through frozen HyperSL...')
        self._scene_emb = self.netbridge.encode_scene(
            padded_cube_hwc, self._wave_target,
            out_dtype=torch.float16, out_device='cpu', verbose=verbose)
        self._scene_half = half
        return self._scene_emb

    def attach_scene_cache(self, scene_emb, half=4):
        """Reuse a scene encoding built by an earlier seed (pixels are seed-invariant)."""
        self._scene_emb = scene_emb
        self._scene_half = half

    def set_eval_gather(self, r_rows, r_cols, ir_rows, ir_cols):
        """
        Ordinal -> (row, col) for the two covered loaders.

        Ordinal position IS patch identity here because both loaders are built
        with shuffle=False over a fixed imdb slice:
          ir_t_test_loader -> imdb['set']==2 -> global samples [nTrain, nTrain+nTest_ir)
          r_t_test_loader  -> imdb['set']==3 -> global samples [nTrain+nTest_ir, end)
        so loader-ordinal i maps to Row_loader/Column_loader at a fixed offset.
        """
        def _t(a):
            return torch.as_tensor(np.asarray(a), dtype=torch.long)
        self._eval_rc = {'rt': (_t(r_rows), _t(r_cols)),
                         'irt': (_t(ir_rows), _t(ir_cols))}

    def clear_eval_cache(self):
        self._scene_emb = None
        self._eval_rc = None

    def _scene_gather(self, rows, cols):
        """(B,) centre coords -> (B, 2h+1, 2h+1, hypersl_dim) fp32 on device."""
        h = self._scene_half
        d = torch.arange(-h, h + 1, device=self._scene_emb.device)
        rr = rows.to(self._scene_emb.device)[:, None, None] + d[None, :, None]
        cc = cols.to(self._scene_emb.device)[:, None, None] + d[None, None, :]
        return self._scene_emb[rr, cc].to(self.device, torch.float32)

    def _eval_embed(self, x, task, ordinal, batch_rows=None, batch_cols=None):
        """
        Cache-or-compute for the two covered test sites. Returns the same
        (B, P, P, hypersl_dim) that encode_patches(x, _wave_target) returns, so
        the forward_from_embeddings(...) half of each call site is untouched.

        Falls back to encode_patches whenever the cache is absent (Stage 2, or
        any caller that never built it), so no path silently loses coverage.
        """
        if getattr(self, '_scene_emb', None) is None or getattr(self, '_eval_rc', None) is None:
            return self.netbridge.encode_patches(x, self._wave_target)
        rows, cols = self._eval_rc[task]
        b = x.shape[0]
        sl = slice(ordinal, ordinal + b)
        r, c = rows[sl], cols[sl]
        if r.numel() != b:
            raise RuntimeError(
                f"[scene] ordinal drift on '{task}': batch of {b} at offset "
                f"{ordinal} but only {r.numel()} coords remain. The loader is "
                f"not the one set_eval_gather() was given, or it was shuffled.")
        # r_t_test_loader yields (img, target, row, clo); when those are present
        # they are a free consistency check on the ordinal assumption.
        if batch_rows is not None:
            br = torch.as_tensor(batch_rows).cpu().long()
            bc = torch.as_tensor(batch_cols).cpu().long()
            if not (torch.equal(br, r.cpu()) and torch.equal(bc, c.cpu())):
                raise RuntimeError(
                    f"[scene] coord mismatch on '{task}' at offset {ordinal}: "
                    f"loader says {br[:3].tolist()}/{bc[:3].tolist()}, cache says "
                    f"{r[:3].tolist()}/{c[:3].tolist()}.")
        return self._scene_gather(r, c)

    def sample_cached_episode(self, IR_class_list, R_class_list, num_per_class):
        """
        Sample one episode's worth of patches from the pre-built cache and
        return GPU fp32 tensors ready for set_cached_input().

        Local label assignment matches Task/get_HBKC_data_loader with thre=1/2/3:
          IR source / IR target -> labels 0 .. len(IR_class_list)-1
          R  source             -> labels 0 .. len(R_class_list)-1

        Returns
        -------
        irt_s_emb, irt_s_lab  (B_ir, 9, 9, D) fp32 GPU  (source IR patches)
        irt_t_emb, irt_t_lab  (B_ir, 9, 9, D) fp32 GPU  (target IR patches)
        rt_s_emb,  rt_s_lab   (B_r,  9, 9, D) fp32 GPU  (source R patches)
        """
        def _sample(cache, class_list, n_per):
            embs, labs = [], []
            for local_label, cls in enumerate(class_list):
                cached = cache[cls]               # (N, 9, 9, D) fp16 CPU
                N = cached.shape[0]
                idx = random.sample(range(N), min(n_per, N))
                embs.append(cached[idx].float())   # (k, 9, 9, D) fp32 CPU
                labs.extend([local_label] * len(idx))
            emb = torch.cat(embs, dim=0).to(self.device)
            lab = torch.tensor(labs, dtype=torch.long, device=self.device)
            return emb, lab

        irt_s_emb, irt_s_lab = _sample(self._src_cache, IR_class_list, num_per_class)
        rt_s_emb,  rt_s_lab  = _sample(self._src_cache, R_class_list,  num_per_class)
        irt_t_emb, irt_t_lab = _sample(self._tgt_cache, IR_class_list, num_per_class)
        return irt_s_emb, irt_s_lab, irt_t_emb, irt_t_lab, rt_s_emb, rt_s_lab

    def set_cached_input(self, irt_s_emb, irt_s_lab,
                         irt_t_emb, irt_t_lab,
                         rt_s_emb,  rt_s_lab):
        """
        Cache-aware counterpart of set_hyper_input(). Inputs are pre-encoded
        HyperSL embeddings (B, 9, 9, hypersl_dim) fp32 on device. Sets the
        _x_is_preencoded flag so domain_disentangle skips the frozen encoder
        and calls forward_from_embeddings() directly.
        """
        self.x = {'irt_s': irt_s_emb, 'irt_t': irt_t_emb, 'rt_s': rt_s_emb}
        self.y = {'irt_s': irt_s_lab,  'irt_t': irt_t_lab,  'rt_s': rt_s_lab}
        self._x_is_preencoded = True
    # --------------------------------------------------------------------------

    def set_input(self, irt_s, irt_t, rt_s):
            self.x = {'irt_s': irt_s[0].to(self.device),
                      'irt_t': irt_t[0].to(self.device),
                      'rt_s': rt_s[0].to(self.device)}
            self.y = {'irt_s': irt_s[1].to(self.device),
                      'irt_t': irt_t[1].to(self.device),
                      'rt_s': rt_s[1].to(self.device)}


    def set_pair_input(self, irt_s, irt_t, rt_s):
        self.B = irt_s[0]['anchor'].shape[0]
        irt_s_x = torch.cat((irt_s[0]['anchor'], irt_t[0]['negative']), 0)
        irt_s_y = torch.cat((irt_s[1]['anchor'], irt_t[1]['negative']), 0)
        irt_t_x = torch.cat((irt_s[0]['positive'], irt_t[0]['anchor']), 0)
        irt_t_y = torch.cat((irt_s[1]['positive'], irt_t[1]['anchor']), 0)

        self.x = {'irt_s': irt_s_x.to(self.device),
                  'irt_t': irt_t_x.to(self.device),
                  'rt_s': rt_s[0].to(self.device)}
        self.y = {'irt_s': irt_s_y.to(self.device),
                  'irt_t': irt_t_y.to(self.device),
                  'rt_s': rt_s[1].to(self.device)}

    # ================= WGCA-CDZS helper methods ============================

    def set_wavelengths(self, source=None, target=None, clamp=True):
        """
        Install REAL per-band centre wavelengths (nm). Called by __init__ with
        config.source_wavelengths() / config.target_wavelengths(tar); there is
        no other wavelength source. Band counts are checked against config.

        This matters more with a frozen encoder than with a trainable one: the
        pretrained positional encoding was fitted against real band centres and
        cannot adapt to a mismatched grid.
        """
        def _prep(w, n_expected, name):
            w = torch.as_tensor(w, dtype=torch.float32).flatten()
            if w.numel() != n_expected:
                raise ValueError(f"{name}: got {w.numel()} wavelengths, expected {n_expected}")
            return clamp_below_400nm(w, mode='clamp' if clamp else 'warn').to(self.device)
        if source is not None:
            self._wave_source = _prep(source, _cfg.CHIKUSEI['channels'], 'source')
            print(f"[WGCA-CDZS] source wavelengths: {self._wave_source.numel()} bands, "
                  f"{self._wave_source.min():.1f}-{self._wave_source.max():.1f} nm")
        if target is not None:
            self._wave_target = _prep(target, _cfg.DATASETS[self.tardet]['channels'], 'target')
            print(f"[WGCA-CDZS] target wavelengths: {self._wave_target.numel()} bands, "
                  f"{self._wave_target.min():.1f}-{self._wave_target.max():.1f} nm")

    def load_hypersl_checkpoint(self, ckpt_path):
        """
        Load pretrained HyperSL encoder weights. Raises on an incomplete load
        rather than leaving blocks randomly initialised -- a partial load still
        trains and still produces plausible losses, so it must fail loudly.
        Expected for 10_base_mask95_checkpoint.pt (the 'small' preset):
        128/174 tensors loaded, 46 decoder keys dropped, no missing keys.
        """
        missing, unexpected = self.netbridge.encoder.load_pretrained(ckpt_path)
        if missing:
            raise RuntimeError(
                f"Incomplete HyperSL load: {len(missing)} missing keys, e.g. {missing[:5]}. "
                f"Preset mismatch. small(256,8,8) base(512,24,16) large(1024,32,32).")
        self._hypersl_loaded = True
        return missing, unexpected

    def verify_optimizer_wiring(self):
        """
        Read-only. BUG 1 was an optimizer pointed at the wrong module and it was
        invisible for the life of the upstream codebase because the loss still
        fell. Asserts by object identity that each optimizer holds only its own
        module's parameters, that none is empty, and that no parameter is shared
        between two optimizers (which would double its effective step size).
        Safe to call at any point in Stage 1 or Stage 2.
        """
        pairs = [('optbridge', self.netbridge), ('optG_T', self.netG_T),
                 ('optG_D', self.netG_D),       ('optD_D', self.netD_D)]
        pairs += [('opt' + n, getattr(self, 'net' + n)) for n in self.adv_d_names]
        pairs += [('optC_R', self.netC_R),       ('optC_IR', self.netC_IR),
                  ('optFS', self.netFS),         ('optprojector', self.netprojector)]
        errors, seen = [], {}
        for opt_name, module in pairs:
            opt_ids = {id(p) for g in getattr(self, opt_name).param_groups for p in g['params']}
            mod_ids = {id(p) for p in module.parameters()}
            if not opt_ids:
                errors.append(f"{opt_name}: holds ZERO parameters")
            stray = opt_ids - mod_ids
            if stray:
                errors.append(f"{opt_name}: {len(stray)} params not in {module.__class__.__name__}")
            for pid in opt_ids:
                if pid in seen:
                    errors.append(f"{opt_name} shares a parameter with {seen[pid]}")
                seen[pid] = opt_name
        # With freeze_encoder=True, optbridge must cover every TRAINABLE bridge
        # param. Both sides filter requires_grad: `pe` and `mask_token` are
        # nn.Parameter(requires_grad=False) scaffolding kept for checkpoint key
        # compatibility and must be excluded from both counts.
        n_opt = sum(p.numel() for g in self.optbridge.param_groups for p in g['params'])
        n_all = sum(p.numel() for p in self.netbridge.parameters() if p.requires_grad)
        if n_opt != n_all:
            errors.append(f"optbridge covers {n_opt/1e6:.3f}M of {n_all/1e6:.3f}M trainable bridge params")
        if errors:
            raise RuntimeError("Optimizer wiring FAILED:\n  " + "\n  ".join(errors))
        n_enc = sum(p.numel() for p in self.netbridge.encoder.parameters())
        n_enc_train = sum(p.numel() for p in self.netbridge.encoder.parameters() if p.requires_grad)
        # Input width of each f_di discriminator, read off its first Linear --
        # the object that runs, not the number we meant to build.
        d_in = ' '.join(f"{n} in={self._first_linear_in(getattr(self, 'net' + n))}"
                        for n in self.adv_d_names)
        print(f"[WGCA-CDZS] optimizer wiring OK | trainable {n_opt/1e6:.3f}M "
              f"(proj+{CFG_SEQ_BACKBONE}) | encoder {n_enc/1e6:.2f}M frozen, {n_enc_train/1e6:.3f}M trainable "
              f"| adv={self.adv_mode} {d_in}")

    @staticmethod
    def _first_linear_in(net):
        for m in net.modules():
            if isinstance(m, nn.Linear):
                return m.in_features
        return None

    def verify_adversary(self):
        """
        STAGE 1 ONLY, call right after verify_bridge_trains(): reads the
        gradients that its real update() left on the discriminators.

        Checks the cond_entropy adversary:
          (a) D_R and D_IR exist, and no class-blind D_DI (removed arm);
          (b) each one's input width is 128 + K (conditional);
          (c) each one received gradient in domain_disentangle (zero_grad uses
              set_to_none, so .grad is None iff nothing reached it);
          (d) the weights of that step lie in [0, 1]. At random init the
              classifier is near-uniform, so they should be near 0 -- that is
              the weighting doing the old warm-up's job.
        """
        want = {'D_R': 128 + self.rt_class, 'D_IR': 128 + self.irt_class}
        errors = []
        for n in ('D_R', 'D_IR', 'D_DI'):
            if (n in want) != hasattr(self, 'net' + n):
                errors.append(f"net{n} {'missing' if n in want else 'present'}")
        for n, width in want.items():
            net = getattr(self, 'net' + n, None)
            if net is None:
                continue
            got = self._first_linear_in(net)
            if got != width:
                errors.append(f"net{n} input width {got}, expected {width}")
            if any(p.grad is None for p in net.parameters()):
                errors.append(f"net{n} received no gradient in domain_disentangle")
        stats = self.pop_adv_stats()
        if set(stats) != {'irt_s', 'irt_t', 'rt_s'}:
            errors.append(f"no cond_entropy weights recorded for all three streams: {stats}")
        elif not all(0.0 <= v <= 1.0 for v in stats.values()):
            errors.append(f"cond_entropy weights outside [0, 1]: {stats}")
        if errors:
            raise RuntimeError("Adversary check FAILED:\n  " + "\n  ".join(errors))
        w = ('' if not stats else ' | mean w at init '
             + ' '.join(f'{k} {v:.3f}' for k, v in sorted(stats.items())))
        print(f"[WGCA-CDZS] adversary OK | adv={self.adv_mode} | "
              + ' '.join(f'{n} in={v}' for n, v in want.items()) + ' | all received gradient' + w)

    def verify_bridge_trains(self, batch=2):
   
        cs, ct = self._wave_source.numel(), self._wave_target.numel()
        before = {n: p.detach().clone()
                  for n, p in self.netbridge.named_parameters() if p.requires_grad}
        self.set_hyper_input(
            irt_s=torch.rand(batch, cs, 9, 9),
            irt_s_lab=torch.randint(0, self.irt_class, (batch,)),
            irt_t=torch.rand(batch, ct, 9, 9),
            irt_t_lab=torch.randint(0, self.irt_class, (batch,)),
            rt_s=torch.rand(batch, cs, 9, 9),
            rt_s_lab=torch.randint(0, self.rt_class, (batch,)))
        losses = self.update()

        no_grad = [n for n, p in self.netbridge.named_parameters()
                   if p.requires_grad and p.grad is None]
        unmoved = [n for n, p in self.netbridge.named_parameters()
                   if p.requires_grad and torch.equal(before[n], p.detach())]
        enc_grad = [n for n, p in self.netbridge.encoder.named_parameters()
                    if p.grad is not None]
        if no_grad:
            raise RuntimeError(f"{len(no_grad)} trainable bridge params got NO gradient, "
                               f"e.g. {no_grad[:5]}. The bridge is not training.")
        if unmoved:
            raise RuntimeError(f"{len(unmoved)} trainable bridge params did not move, "
                               f"e.g. {unmoved[:5]}.")
        if enc_grad:
            raise RuntimeError(f"{len(enc_grad)} FROZEN encoder params got gradient, e.g. "
                               f"{enc_grad[:5]}. freeze_encoder did not take.")
        if any(n.startswith('encoder.') for n in before):
            raise RuntimeError("Encoder params are trainable; expected freeze_encoder=True.")
        prj = [n for n in before if n.startswith('proj')]
        mam = [n for n in before if n.startswith('mamba')]
        print(f"[WGCA-CDZS] gradient flow OK | {len(before)} trainable tensors moved "
              f"(proj {len(prj)}, mamba {len(mam)}) | encoder received no gradient | "
              f"losses={[round(float(l), 4) for l in losses]}")
        return losses

    def verify_checkpoint_loaded(self):
        """
        STAGE 2. Read-only -- deliberately NOT verify_bridge_trains(), which runs
        a real update() and would overwrite the weights just loaded.
        """
        if not getattr(self, '_load_report', None):
            raise RuntimeError("load_networks() has not been called.")

        rep = self._load_report
        missing = [k for k, v in rep.items() if v == 'missing']
        identical = [k for k, v in rep.items() if v == 'loaded-identical']
        bad = [k for k, v in rep.items()
               if v not in ('loaded', 'skipped', 'loaded-noparams',
                            'missing', 'loaded-identical')]

        if missing:
            raise RuntimeError(
                f"Handoff incomplete: {len(missing)} checkpoint(s) missing {missing}. "
                f"These modules still hold random init. (load_networks was called "
                f"with strict=False; with strict=True it would have raised earlier.)")
        if identical:
            raise RuntimeError(
                f"Checkpoint(s) loaded but changed nothing: {identical}. Every "
                f"parameter is bit-identical to the random init, which means the "
                f"file was written from an untrained model. load_state_dict "
                f"reports success in this case, so it is checked explicitly.")
        if bad:
            raise RuntimeError(f"Handoff incomplete: {[(k, rep[k]) for k in bad]}")

        # The count that used to be printed alongside "OK" while being zero.
        n = sum(1 for v in rep.values() if v in ('loaded', 'loaded-noparams'))
        expected = [m for m in self.model_names if m not in CFG_ADV_DISCRIMINATORS]
        if n == 0:
            raise RuntimeError(
                "Handoff produced 0 populated modules. Every entry in the load "
                "report is 'skipped' (the discriminators), which is what an "
                "empty checkpoint directory looks like. Refusing to report metrics "
                "from a randomly-initialised model.")
        if n < len(expected):
            raise RuntimeError(
                f"Handoff populated {n}/{len(expected)} expected modules "
                f"({expected}). Report: {rep}")

        if not all(torch.isfinite(p).all() for p in self.netbridge.encoder.parameters()):
            raise RuntimeError("Loaded encoder contains non-finite values.")
        print(f"[WGCA-CDZS] checkpoint handoff OK | {n}/{len(expected)} modules populated | "
              f"discriminators skipped by design (Stage 2 does not use them)")

    # ======================================================================

    def _get_opts(self, model_names):

        opts = []
        for name in model_names:
            opt = getattr(self, 'opt' + name)
            opts.append(opt)

        return opts

    def update(self):
  


        self.global_step += 1

        loss1 = self.domain_disentangle()
        # self.domain_disentangle()
        loss2, loss3 = self.class_disentangle()
        # loss2, loss3 = loss1, loss1
        loss4 = self.collab_learning()

        return loss1, loss2, loss3, loss4

    # ===== f_di adversarial alignment: cond_entropy ==============================
    def _f_di_adversary(self, task, f_di, di_class_pred):
        """
        Discriminator logits for GRL(f_di) and the per-sample weight for its BCE.
        D_R / D_IR on [GRL(f_di) || one-hot(argmax)], one-hot from step 1, and
        w = 1 - H(p)/log K per sample.
        """
        # one-hot from the model's OWN prediction, detached -- never from
        # self.y[task]: rt_t-style samples have no label, and conditioning
        # must behave identically with or without one.
        n_cls = self.rt_class if task == 'rt_s' else self.irt_class
        netD_cond = self.netD_R if task == 'rt_s' else self.netD_IR
        cond = F.one_hot(di_class_pred.argmax(dim=1).detach(),
                         num_classes=n_cls).float()
        domain_pred = netD_cond(torch.cat([self.GRL(f_di).flatten(1), cond], dim=1))

        # Normalised certainty of the SAME prediction that chose the
        # one-hot. Computed under no_grad: if w carried gradient, the cheapest
        # way to shrink the adversarial loss would be to make the classifier
        # less sure of itself (raise H -> lower w), which is the opposite of
        # what we want from it.
        with torch.no_grad():
            logp = F.log_softmax(di_class_pred.float(), dim=1)
            ent = -(logp.exp() * logp).sum(dim=1)
            w = (1.0 - ent / math.log(n_cls)).clamp_(0.0, 1.0)
            self._adv_w_sum[task] = self._adv_w_sum.get(task, 0.0) + w.sum()
            self._adv_w_n[task] = self._adv_w_n.get(task, 0) + w.numel()
        return domain_pred, w

    def _f_di_adv_loss(self, domain_pred, target, w):
        """BCE for the f_di discriminator: mean_i( w_i * BCE_i ), not divided by
        mean(w), so an uncertain batch contributes a smaller adversarial term.
        The GRL sits upstream of the discriminator, so the same w scales both
        D's own update and the reversed gradient that reaches G_T and the
        bridge."""
        per = F.binary_cross_entropy_with_logits(domain_pred, target, reduction='none')
        return (per.reshape(per.shape[0], -1).mean(dim=1) * w).mean()

    def pop_adv_stats(self):
        """Mean cond_entropy weight per stream since the last call, then reset."""
        out = {k: float(self._adv_w_sum[k]) / max(self._adv_w_n[k], 1)
               for k in self._adv_w_sum}
        self._adv_w_sum, self._adv_w_n = {}, {}
        return out
    # ===========================================================================

    def domain_disentangle(self):
        updated_models = ['C_R', 'C_IR', 'D_D'] + self.adv_d_names + ['G_T', 'G_D']
        opts = self._get_opts(updated_models)
        for opt in opts:
            opt.zero_grad()
        self.optbridge.zero_grad()

        # (B, C_domain, 9, 9) -> bridge -> (B, 128, 9, 9)
        #                     -> flatten(2).transpose(1,2) -> (B, 81, 128)
        #
        # When the patch cache is active (set_cached_input was called), self.x
        # already holds (B, 9, 9, hypersl_dim) HyperSL embeddings. We skip the
        # frozen encoder entirely and call forward_from_embeddings() directly,
        # which runs only the trainable proj+T layers. The autograd graph
        # is identical from proj onward; gradient clipping and optbridge.step()
        # in collab_learning are unaffected.
        def _apply_bridge(x, wave):
            if getattr(self, '_x_is_preencoded', False):
                # x: (B, 9, 9, hypersl_dim) -- HyperSL already done, skip encoder
                return self.netbridge.forward_from_embeddings(x).flatten(2).transpose(1, 2)
            # x: (B, C, 9, 9) raw patches -- full bridge (encode + proj + Transformer)
            return self.netbridge(x, wave).flatten(2).transpose(1, 2)

        self.x['irt_s'] = _apply_bridge(self.x['irt_s'], self._wave_source)
        self.x['irt_t'] = _apply_bridge(self.x['irt_t'], self._wave_target)
        self.x['rt_s']  = _apply_bridge(self.x['rt_s'],  self._wave_source)
   
        self._x_is_preencoded = False

        loss1 = 0
        for task in self.x:
            f_ci = self.netG_D(self.x[task])
            f_di = self.netG_T(self.x[task])

            task_loss = 0
            if task == 'rt_s':
                di_class_pred = self.netC_R(f_di)
            else:
                di_class_pred = self.netC_IR(f_di)

            #  classification loss
            task_loss += self.criterion_xent(di_class_pred, self.y[task]) * self.fs_loss_coeff[task] / 3

            # f_di adversary (cond_entropy): D_R / D_IR on the conditional
            # input, and the per-sample certainty weight w.
            domain_pred, adv_w = self._f_di_adversary(task, f_di, di_class_pred)
            ci_domain_pred = self.netD_D(f_ci)   # unconditional by design

            if task == 'irt_t':
                domain_loss = self.criterion_adv(ci_domain_pred, torch.ones(ci_domain_pred.shape).to(self.device)) + \
                              self._f_di_adv_loss(domain_pred, torch.ones(domain_pred.shape).to(self.device), adv_w)
                # print('irt_t domain loss:', domain_loss)
            else:
                domain_loss = self.criterion_adv(ci_domain_pred, torch.zeros(ci_domain_pred.shape).to(self.device)) + \
                              self._f_di_adv_loss(domain_pred, torch.zeros(domain_pred.shape).to(self.device), adv_w)
                # print(task+' domain loss:', domain_loss)

            loss1 += task_loss + domain_loss / 3

        loss1.backward(retain_graph=True)

        for opt in opts:
            clip_opt_grad_norm_(opt, GRAD_CLIP_NORM)
        for opt in opts:
            opt.step()

        return loss1

    def class_disentangle(self):
        updated_models = ['C_R', 'C_IR']
        opts = self._get_opts(updated_models)
        for opt in opts:
            opt.zero_grad()

        loss2 = 0
        for task in self.x:
            feat = self.netG_D(self.x[task]).detach()
            if task == 'rt_s':
                class_pred = self.netC_R(feat)
            else:
                class_pred = self.netC_IR(feat)

            loss2 += self.criterion_xent(class_pred, self.y[task]) / 3

        loss2.backward(retain_graph=True)

        for opt in opts:
            clip_opt_grad_norm_(opt, GRAD_CLIP_NORM)
        for opt in opts:
            opt.step()

        #  G_D
        updated_models = ['G_D']
        opts = self._get_opts(updated_models)
        for opt in opts:
            opt.zero_grad()

        loss3 = 0
        for task in self.x:
            feat = self.netG_D(self.x[task])
            if task == 'rt_s':
                class_pred = self.netC_R(feat)
            else:
                class_pred = self.netC_IR(feat)


            loss3 += - torch.mean(F.log_softmax(class_pred, dim=-1)) / 3

        loss3.backward(retain_graph=True)

        for opt in opts:
            clip_opt_grad_norm_(opt, GRAD_CLIP_NORM)
        for opt in opts:
            opt.step()

        return loss2, loss3

    def collab_learning(self):
        # last backward of the episode -> safe to step the bridge now
        updated_models = ['G_T', 'G_D', 'FS', 'C_R', 'C_IR', 'bridge']
        opts = self._get_opts(updated_models)
        for opt in opts:
            opt.zero_grad()

        loss4 = 0

        for task in self.x:
            f_ci = self.netG_D(self.x[task])
            f_di = self.netG_T(self.x[task])
            feat = self.netFS(f_ci, f_di)

            if task == 'rt_s':
                class_pred = self.netC_R(feat)
            else:
                class_pred = self.netC_IR(feat)
            loss4 += self.criterion_xent(class_pred, self.y[task]) * self.fs_loss_coeff[task]

        # retain_graph=False: this is the LAST backward of the
        # episode. The graph from domain_disentangle/class_disentangle was kept
        # alive by retain_graph=True in those phases so optbridge could
        # accumulate gradient across all three phases. After this step the graph
        # is no longer needed; dropping it immediately frees memory rather than
        # waiting for the next set_hyper_input/set_cached_input call to
        # dereference self.x.
        loss4.backward()

        for opt in opts:
            clip_opt_grad_norm_(opt, GRAD_CLIP_NORM)
        for opt in opts:
            opt.step()
        return loss4


    def test(self, r_test_loader, r_task, ir_test_loader, ir_task, rt_s_data, rt_s_lab,
             SELF_s2t=None, rt_s_preencoded=False):
        models = [self.netbridge, self.netG_D, self.netG_T, self.netFS, self.netC_R, self.netC_IR, self.netprojector]
        for model in models:
            model.eval()
        di_correct = 0
        correct = 0
        count, count_ir = 0, 0

        IR_predict = np.array([], dtype=np.int64)
        IR_labels = np.array([], dtype=np.int64)
        R_predict = np.array([], dtype=np.int64)
        R_labels = np.array([], dtype=np.int64)

        re_fea = torch.tensor(np.array([], dtype=np.int64))
        re_data = torch.tensor(np.array([], dtype=np.int64))

        # ALL_predict = np.array([], dtype=np.int64)
        # ALL_labels = np.array([], dtype=np.int64)

        if SELF_s2t is None:
            ##### save rt_s mean features
            print('rt_s')
        

            for i in range(self.rt_class):
                index = torch.where(rt_s_lab == i)[0]
                da = rt_s_data[index, :]
                with torch.no_grad():
                    da = da.to(self.device)
                    if rt_s_preencoded:
                        # da is (k, 9, 9, hypersl_dim) -- pre-encoded embedding
                        da = self.netbridge.forward_from_embeddings(da).flatten(2).transpose(1, 2)
                    else:
                        # da is (k, C_src, 9, 9) -- raw patches, run full bridge
                        da = self.netbridge.forward_from_embeddings(
                            self.netbridge.encode_patches(da, self._wave_source)
                        ).flatten(2).transpose(1, 2)
                    f_ci, f_di = self.netG_D(da), self.netG_T(da)
                    feat = self.netFS(f_ci, f_di)
                self.rt_s_proto[i, ] = torch.squeeze(torch.mean(feat, dim=0))

            # ---- Target-side anchor -------------------------------------------
            # CONTRACT for rt_s2t_list, relied on by every consumer downstream
            # (the remap below, label_project(), project2RT(), Stage 2):
            #
            #     rt_s2t_list[i] = POSITION IN self.rt_list of the target class
            #                      that C_r output index i corresponds to.
            #
            # so the final label of a sample predicted as i is
            # rt_list[rt_s2t_list[i]]. Slot k of rt_t_proto must therefore mean
            # "target class rt_list[k]" -- that invariant is what makes the
            # two-step remap valid, and it is the thing an unanchored K-Means
            # cannot supply: sklearn's centroid order is arbitrary, so slot k
            # was some unknown class and rt_list[k] was a coin flip (1/K! of
            # being right even with a perfect classifier).
            if _ZS_ASSIGN == 'gt_proto':

                _feats_by_slot = [[] for _ in range(self.rt_class)]
                with torch.no_grad():
                    for _x, _y, _row, _clo in r_test_loader:
                        _x = _x.to(self.device)
                        _x = self.netbridge.forward_from_embeddings(
                            self.netbridge.encode_patches(_x, self._wave_target)).flatten(2).transpose(1, 2)
                        _fci, _fdi = self.netG_D(_x), self.netG_T(_x)
                        # reshape, not squeeze: squeeze() collapses the batch
                        # axis too when a trailing batch has exactly 1 sample,
                        # which would make the boolean mask index the wrong dim.
                        _f = self.netFS(_fci, _fdi).detach().cpu().reshape(_x.shape[0], -1)
                        _yc = _y.cpu() if torch.is_tensor(_y) else torch.as_tensor(_y)
                        for k, cls in enumerate(self.rt_list):
                            _m = (_yc == int(cls))
                            if _m.any():
                                _feats_by_slot[k].append(_f[_m])
                for k in range(self.rt_class):
                    if _feats_by_slot[k]:
                        self.rt_t_proto[k, ] = torch.cat(_feats_by_slot[k], dim=0).mean(dim=0).to(self.rt_t_proto.device)

                # Cosine similarity, then OPTIMAL one-to-one assignment.
                # sim_matrix[k, i] = sim(source proto i, target slot k).
                for i in range(self.rt_class):
                    sim = torch.cosine_similarity(
                        torch.unsqueeze(self.rt_s_proto[i, ], dim=0), self.rt_t_proto, dim=1)
                    self.sim_matrix[:, i] = sim
                # Kuhn-Munkres replaces the upstream greedy argsort loop, which
                # could cascade (one wrong high-similarity pair forces every
                # later pair off by one) and had no termination guard.
                _rows, _cols = linear_sum_assignment(-self.sim_matrix.cpu().numpy())
                s2t = torch.zeros([self.rt_class, ])
                for _k, _i in zip(_rows, _cols):
                    s2t[_i] = int(_k)          # source index _i -> rt_list position _k
                self.rt_s2t_list = s2t
                print('rt_s2t_list: ', self.rt_s2t_list)
            else:
                # Strict zero-shot path. No target label is touched here at all.
                # The assignment is deferred to scoring time and solved once,
                # below, by Kuhn-Munkres on the confusion matrix.
                self.rt_s2t_list = None
            # ========== END ALIGNMENT: labels permitted below this line ==========
        else:
            self.rt_s2t_list = SELF_s2t
        # print('rt_s2t_list: ', self.rt_s2t_list)

        #####
        # R-task
        flag = 0
        _raw_p, _raw_di, _raw_y = [], [], []
        _ord = 0
        with torch.no_grad():
            for x, y, row, clo in r_test_loader:
                x = x.to(self.device)
                # if flag == 0:
                #     re_data = x[:, :, 4, 4].cpu()
                # else:
                #     re_data = torch.cat([re_data, x[:, :, 4, 4].cpu()], dim=0)
                # HOT SITE 1 of 2. Was encode_patches() -- see the scene-cache
                # block above. This loader yields row/clo, so they are passed
                # in as a consistency check on the ordinal mapping.
                _e = self._eval_embed(x, 'rt', _ord, batch_rows=row, batch_cols=clo)
                _ord += x.shape[0]
                x = self.netbridge.forward_from_embeddings(_e).flatten(2).transpose(1, 2)

                f_ci, f_di = self.netG_D(x), self.netG_T(x)
                if r_task == 'rt' or r_task == 'rs':
                    di_pred = self.netC_R(f_di)
                elif r_task == 'irt' or r_task == 'irs':
                    di_pred = self.netC_IR(f_di)

                # di_correct += torch.sum(torch.argmax(di_pred, dim=1) == y).item()
                di_lab = torch.argmax(di_pred, dim=1)
                # for la_i in range(len(self.rt_list)):
                #     di_lab[di_lab == la_i] = self.rt_list[la_i]

                feat = self.netFS(f_ci, f_di)
                if r_task == 'rt' or r_task == 'rs':
                    pred = self.netC_R(feat)
                elif r_task == 'irt' or r_task == 'irs':
                    pred = self.netC_IR(feat)

                # feature store for Graph
                # flatten(1), not squeeze(): a bare .squeeze() drops the BATCH
                # dimension when the last loader batch holds exactly one pixel
                # (test count == 1 mod batch_size), and the cat below then fails
                # with 'got 2 and 1'. flatten(1) keeps dim 0 whatever the size.
                if flag == 0:
                    self.feat_data = feat.flatten(1)
                    flag = 1
                else:
                    self.feat_data = torch.cat([self.feat_data, feat.flatten(1)], dim=0)
                #

                p_lab = torch.argmax(pred, dim=1)

                # Accumulate RAW head-local indices (0 .. rt_class-1). The
                # remap is applied once, after the loop, because under
                # ZS_ASSIGN='hungarian' the permutation is not known until the
                # full confusion matrix has been seen.
                _raw_p.append(p_lab.cpu())
                _raw_di.append(di_lab.cpu())
                _raw_y.append(y.cpu() if torch.is_tensor(y) else torch.as_tensor(y))

            # ---- Resolve the head-index -> class permutation, once ----------
            _p  = torch.cat(_raw_p).long()
            _di = torch.cat(_raw_di).long()
            _yy = torch.cat(_raw_y).long()
            _rt = torch.as_tensor(self.rt_list, dtype=torch.long)

            if self.rt_s2t_list is None:
                # ZS_ASSIGN='hungarian'. Solve the optimal one-to-one mapping
                # between C_r output indices and target relevant classes.
                # conf[i, k] = #{samples : C_r predicted i AND true class is
                # rt_list[k]}. Maximising the trace of the permuted matrix is
                # the Kuhn-Munkres assignment problem. Labels enter HERE and
                # nowhere else -- no gradient, no clustering, no model state
                # depends on them, so training remains strictly zero-shot.
                conf = torch.zeros(self.rt_class, self.rt_class, dtype=torch.long)
                for k, cls in enumerate(self.rt_list):
                    _m = (_yy == int(cls))
                    if _m.any():
                        conf[:, k] = torch.bincount(_p[_m], minlength=self.rt_class)
                _rows, _cols = linear_sum_assignment(-conf.numpy())
                s2t = torch.zeros([self.rt_class, ])
                for _i, _k in zip(_rows, _cols):
                    s2t[_i] = int(_k)      # C_r index _i -> rt_list position _k
                self.rt_s2t_list = s2t
                print('rt_s2t_list: ', self.rt_s2t_list)

            # Single remap, replacing the old two-pass in-loop version:
            #     head index i  ->  rt_list[ rt_s2t_list[i] ]
            # The old code emitted rt_list[i'] where i' was a K-Means slot with
            # no relation to rt_list, which is what made R accuracy a lottery.
            _perm = torch.as_tensor(self.rt_s2t_list).long().cpu()
            if _perm.numel() != self.rt_class or len(set(_perm.tolist())) != self.rt_class:
                raise ValueError(
                    f"rt_s2t_list must be a permutation of 0..{self.rt_class - 1}, "
                    f"got {_perm.tolist()}")
            p_lab_g  = _rt[_perm[_p]]
            di_lab_g = _rt[_perm[_di]]

            R_predict = np.append(R_predict, p_lab_g.numpy())
            R_labels  = np.append(R_labels,  _yy.numpy())
            count     = _yy.numel()
            correct    = int((p_lab_g  == _yy).sum())
            di_correct = int((di_lab_g == _yy).sum())

            R_di_accuracy = di_correct / count * 100
            R_accuracy = correct / count * 100

            # IR test
            di_correct = 0
            correct = 0
            count, count_ir = 0, 0
            _ord_ir = 0
            for x, y in ir_test_loader:

                x = x.to(self.device)
                # HOT SITE 2 of 2. Was encode_patches(). matcifar (train=3)
                # yields only (img, target) -- no row/col -- which is exactly
                # why the mapping is ordinal rather than keyed. shuffle=False
                # on this loader is what makes that well-defined.
                _e = self._eval_embed(x, 'irt', _ord_ir)
                _ord_ir += x.shape[0]
                x = self.netbridge.forward_from_embeddings(_e).flatten(2).transpose(1, 2)

                f_ci, f_di = self.netG_D(x), self.netG_T(x)
                if ir_task == 'rt' or ir_task == 'rs':
                    di_pred = self.netC_R(f_di)
                elif ir_task == 'irt' or ir_task == 'irs':
                    di_pred = self.netC_IR(f_di)
                # di_correct += torch.sum(torch.argmax(di_pred, dim=1) == y).item()

                feat = self.netFS(f_ci, f_di)

                if ir_task == 'rt' or ir_task == 'rs':
                    pred = self.netC_R(feat)
                elif ir_task == 'irt' or ir_task == 'irs':
                    pred = self.netC_IR(feat)
                # correct += torch.sum(torch.argmax(pred, dim=1) == y).item()
                # count += len(y)

                p_lab = torch.argmax(pred, dim=1)
                di_lab = torch.argmax(di_pred, dim=1)
                # for la_i in range(len(self.irt_list)):
                #     p_lab[p_lab == la_i] = self.irt_list[la_i]
                #     di_lab[di_lab == la_i] = self.irt_list[la_i]
                ir_index_list, ir_di_index_list = [], []
                for la_i in range(self.irt_class):
                    ind_i = torch.where(p_lab == la_i)[0]
                    ir_index_list.append(ind_i)
                    di_ind_i = torch.where(di_lab == la_i)[0]
                    ir_di_index_list.append(di_ind_i)
                for la_i in range(len(self.irt_list)):
                    ind_i = ir_index_list[la_i]
                    di_ind_i = ir_di_index_list[la_i]
                    p_lab[ind_i] = self.irt_list[la_i]
                    di_lab[di_ind_i] = self.irt_list[la_i]
                # correct += torch.sum(p_lab == y).item()
                # count += len(y)

                IR_predict = np.append(IR_predict, p_lab.cpu().numpy())
                IR_labels = np.append(IR_labels, y)
                # FIX: recomputed argmax from raw logits, discarding the di_lab the loop
                # above had just remapped from head-local indices to global class
                # ids -- comparing local-space predictions to global-space y.
                # Diagnostic only; IR_accuracy was never affected.
                di_correct += torch.sum(di_lab == y.to(self.device)).item()
                correct += torch.sum(p_lab == y.to(self.device)).item()
                count_ir += len(y)


            IR_di_accuracy = di_correct / count_ir * 100
            IR_accuracy = correct / count_ir * 100


        for model in models:
            model.train()

        return R_accuracy, R_di_accuracy, IR_accuracy, IR_di_accuracy, R_predict, R_labels, IR_predict, IR_labels, self.rt_s2t_list#, re_fea.numpy()

    def getRTfeas(self, ft_iter, aug1_iter, aug2_iter, SELF_s2t=None, ITER=0):
        ft_iter = iter(ft_iter)
        aug1_iter = iter(aug1_iter)
        aug2_iter = iter(aug2_iter)

        models = [self.netG_D, self.netG_T, self.netFS, self.netC_R]
        for model in models:
            model.eval()

        di_correct = 0
        correct = 0
        count, count_ir = 0, 0

        R_predict = np.array([], dtype=np.int64)
        R_labels = np.array([], dtype=np.int64)

        fi_fea = torch.tensor(np.array([], dtype=np.int64))
        aug1_fea = torch.tensor(np.array([], dtype=np.int64))
        aug2_fea = torch.tensor(np.array([], dtype=np.int64))

        # ALL_predict = np.array([], dtype=np.int64)
        # ALL_labels = np.array([], dtype=np.int64)

        if SELF_s2t is None:
            print('Error*******************************')
        else:
            self.rt_s2t_list = SELF_s2t
        print('rt_s2t_list: ', self.rt_s2t_list)
        flag = 0
        _n_di, _n_ds, _n_fu, _n_dl = [], [], [], []   # Step A: per-node L2 norms
        # ITER = math.ceil(3297 / 128)
        with torch.no_grad():
            for iteration in range(ITER):
                im, lab, row_bat, clo_bat = next(ft_iter)
                im_q, _ = next(aug1_iter)
                im_k, _ = next(aug2_iter)
                im = im.to(self.device)
                im_q = im_q.to(self.device)
                im_k = im_k.to(self.device)
                im = self.netbridge.forward_from_embeddings(self.netbridge.encode_patches(im, self._wave_target)).flatten(2).transpose(1, 2)
                im_q = self.netbridge.forward_from_embeddings(self.netbridge.encode_patches(im_q, self._wave_target)).flatten(2).transpose(1, 2)
                im_k = self.netbridge.forward_from_embeddings(self.netbridge.encode_patches(im_k, self._wave_target)).flatten(2).transpose(1, 2)

                f_ci, f_di = self.netG_D(im), self.netG_T(im)
                aug1_ci, aug1_di = self.netG_D(im_q), self.netG_T(im_q)
                aug2_ci, aug2_di = self.netG_D(im_k), self.netG_T(im_k)

                f_feat = self.netFS(f_ci, f_di)
                aug1_feat = self.netFS(aug1_ci, aug1_di)
                aug2_feat = self.netFS(aug2_ci, aug2_di)
                _n_di.append(f_di.flatten(1).norm(dim=1).cpu())
                _n_ds.append(f_ci.flatten(1).norm(dim=1).cpu())
                _n_fu.append(f_feat.flatten(1).norm(dim=1).cpu())
                _n_dl.append((f_feat - f_di).flatten(1).norm(dim=1).cpu())

                f_pred = self.netC_R(f_feat)
                aug1_pred = self.netC_R(aug1_feat)
                aug2_pred = self.netC_R(aug2_feat)

                if flag == 0:
                    # flatten(1), not squeeze() -- see test(): a one-sample final
                    # batch would otherwise lose the batch dimension.
                    fi_fea = f_feat.flatten(1)#.cpu().numpy()
                    aug1_fea = aug1_feat.flatten(1)#.cpu().numpy()
                    aug2_fea = aug2_feat.flatten(1)#.cpu().numpy()
                    flag = 1
                else:
                    fi_fea = torch.cat([fi_fea, f_feat.flatten(1)], dim=0)
                    aug1_fea = torch.cat([aug1_fea, aug1_feat.flatten(1)], dim=0)
                    aug2_fea = torch.cat([aug2_fea, aug2_feat.flatten(1)], dim=0)

                f_p_lab = torch.argmax(f_pred, dim=1)
                aug1_p_lab = torch.argmax(aug1_pred, dim=1)
                aug2_p_lab = torch.argmax(aug2_pred, dim=1)

                # source to target
                index_list, di_index_list = [], []
                for la_i in range(self.rt_class):
                    ind_i = torch.where(f_p_lab == la_i)[0]
                    index_list.append(ind_i)

                for la_i in range(len(self.rt_list)):
                    ind_i = index_list[la_i]
                    f_p_lab[ind_i] = int(self.rt_s2t_list[la_i])



                index_list, di_index_list = [], []
                for la_i in range(self.rt_class):
                    ind_i = torch.where(f_p_lab == la_i)[0]
                    index_list.append(ind_i)
                for la_i in range(len(self.rt_list)):
                    ind_i = index_list[la_i]
                    f_p_lab[ind_i] = self.rt_list[la_i]

                R_predict = np.append(R_predict, f_p_lab.cpu().numpy())
                # R_labels = np.append(R_labels, lab)

                count += len(lab)
                correct += torch.sum(f_p_lab == lab.to(self.device)).item()

            R_accuracy = correct / count * 100
            print('R_accuracy:', R_accuracy)

        for model in models:
            model.train()

        # ---- Step A: feature-scale diagnostic (label-free) -------------------
        def _st(v):
            v = torch.cat(v).float()
            return f'mean {v.mean():.4g}  median {v.median():.4g}  max {v.max():.4g}'
        print(f'[norm] fusion={CFG_FUSION}  R nodes={sum(len(v) for v in _n_fu)}')
        print(f'[norm] |f_DI|   {_st(_n_di)}')
        print(f'[norm] |f_DS|   {_st(_n_ds)}')
        print(f'[norm] |fused|  {_st(_n_fu)}')
        _r = (torch.cat(_n_fu) / torch.cat(_n_di).clamp_min(1e-12))
        print(f'[norm] |fused|/|f_DI|  mean {_r.mean():.4g}  max {_r.max():.4g}')
        # how much the fusion changed f_DI at all; ~0 means netFS is (still)
        # an identity and f_DS has no practical effect on the features
        _d = (torch.cat(_n_dl) / torch.cat(_n_di).clamp_min(1e-12))
        print(f'[norm] |fused-f_DI|/|f_DI|  mean {_d.mean():.4g}  max {_d.max():.4g}')

        # ---- Step B: optional L2 normalisation of the Stage-2 inputs ---------
        if CFG_S2_L2_NORM:
            fi_fea = F.normalize(fi_fea.float(), dim=1)
            aug1_fea = F.normalize(aug1_fea.float(), dim=1)
            aug2_fea = F.normalize(aug2_fea.float(), dim=1)
        print(f'[norm] S2_L2_NORM={CFG_S2_L2_NORM} (GraphSAGE inputs '
              f'{"unit-normalised" if CFG_S2_L2_NORM else "raw"})')

        fi_fea = fi_fea.cpu().numpy()
        aug1_fea = aug1_fea.cpu().numpy()
        aug2_fea = aug2_fea.cpu().numpy()

        return fi_fea, aug1_fea, aug2_fea, R_predict


    def graph_init(self, fea, fea_aug1, fea_aug2, depth=5, in_cha=128, out_cha=64):
        # Warm-start state, reset with every new netSAGE so no run inherits
        # centroids from another.
        self._km_prev = None
        self._km_shift = []
        self._km_cold = 0
        self.GCN_layers = depth
        self.netSAGE = GraphSage(depth, in_cha, out_cha, fea, self.adj_lists, self.device, raw_agu1_features=fea_aug1, raw_aug2_features=fea_aug2)
        self.netSAGE.to(self.device)
        nodes = np.arange(fea.shape[0])
        self.unsupervised_loss = UnsupervisedLoss(self.adj_lists, nodes, self.device)

        params = []
        for param in self.netSAGE.parameters():
            if param.requires_grad:
                params.append(param)
        self.optSAGE = torch.optim.Adam(params, lr=0.01)

    # def finetune(self, graph_data, im_w, im_q, im_k, lab, row_bat, clo_bat, test_loader, rt_s_data, rt_s_lab, SAVE=False,
    #              Epoch=1, Iter=0):
    def finetune(self, graph_data, Epoch=1, Iter=0, randomstate=234):

        fea = torch.tensor(graph_data['fea']).to(self.device)
        fea_aug1 = torch.tensor(graph_data['fea_aug1']).to(self.device)
        fea_aug2 = torch.tensor(graph_data['fea_aug2']).to(self.device)
        gt = torch.tensor(graph_data['gt'])
        no_lab = torch.tensor(graph_data['no_lab'])
        nodes = np.arange(gt.shape[0])
        b_sz = 64
        batches = math.ceil(len(gt) / b_sz)

        print(f'[stage2] R nodes={len(gt)}  rt_class={self.rt_class}  '
              f'lambda1={CFG_LAMBDA1} Q={self.unsupervised_loss.Q} '
              f'num_neg={CFG_SAGE_NUM_NEG} ent={CFG_L2_ENT} ne={CFG_L2_NE}  '
              f'batches/epoch={min(20, batches)} of 20  '
              f'final partition: {CFG_S2_FINAL_KMEANS}', flush=True)
        print(f'[km] init={"warm (from the previous fit)" if CFG_KM_WARM else "fresh k-means++ every step"}',
              flush=True)
        print(f'[rng] RNG_FIX={CFG_RNG_FIX}  '
              f'epoch shuffle={"advancing (P1 fixed)" if CFG_FIX_SHUFFLE else "frozen (upstream)"}  '
              f'walks/negatives={"advancing (P2+P3 fixed)" if CFG_FIX_SAMPLING else "frozen (upstream)"}',
              flush=True)

        # Seed ONCE per finetune() call, from the same `randomstate` the
        # upstream code reseeded with, so a fixed arm is still reproducible.
        _epoch_rng = np.random.RandomState(randomstate)
        self.unsupervised_loss.rng = random.Random(randomstate)

        for epoch in range(Epoch):
            train_nodes = nodes
            # P1: upstream reshuffles with a CONSTANT seed inside the epoch
            # loop, so every epoch gets the same permutation. Fixed, the epoch
            # order advances while the run stays reproducible from `randomstate`.
            train_nodes = shuffle(train_nodes,
                                  random_state=(_epoch_rng if CFG_FIX_SHUFFLE else randomstate))  # 234
            visited_nodes = set()
            # model initial
            # models = [self.netSAGE]
            # for model in models:
            #     model.train()
            # updated_models = ['SAGE']
            # opts = self._get_opts(updated_models)
            # for opt in opts:
            #     opt.zero_grad()
            self.netSAGE.zero_grad()
            self.optSAGE.zero_grad()

            for epo_index in range(20): #batches):
                # 20 batches of 64 is upstream's hardcoded schedule, but a split
                # with fewer than 20 * 64 = 1280 relevant-task pixels runs out of
                # nodes: the plain slice comes back EMPTY, extend_nodes builds no
                # pairs, and its `set(target) < set(unique)` assertion fires on
                # two empty sets (IP seed 20862 has 875 R pixels).
                #
                # Wrapping round the shuffled node list keeps the number of
                # updates per epoch the same on every split, so a short split is
                # not also a shorter-trained one. For any split with >= 1280
                # nodes the modulo never wraps inside the first 20 batches, so
                # the batches are bit-identical to the unguarded code.
                _idx = np.arange(epo_index * b_sz, (epo_index + 1) * b_sz) % len(train_nodes)
                nodes_batch = train_nodes[_idx]
                # Bound to a local so the prediction dump records the value that
                # actually ran. extend_nodes' own default is 6; 100 is what the
                # upstream call site passes.
                _num_neg = CFG_SAGE_NUM_NEG
                nodes_batch = np.asarray(list(self.unsupervised_loss.extend_nodes(nodes_batch, num_neg=_num_neg)))
                visited_nodes |= set(nodes_batch)

                im_w = fea[nodes_batch, :]#.to(self.device)
                im_q = fea_aug1[nodes_batch, :]#.to(self.device)
                im_k = fea_aug2[nodes_batch, :]#.to(self.device)
                lab = no_lab[nodes_batch]
                gt_b = gt[nodes_batch]

                # row_bat = row_bat[np.newaxis, :]
                # clo_bat = clo_bat[np.newaxis, :]
                # mix_row = np.concatenate([row_bat, row_bat, row_bat], axis=1)
                # mix_clo = np.concatenate([clo_bat, clo_bat, clo_bat], axis=1)
                # pos_emb = get_2d_sincos_pos_embed_from_grid(embed_dim=128,
                #                                             grid=np.concatenate([row_bat, clo_bat], axis=0))
                # mix_pos_emb = get_2d_sincos_pos_embed_from_grid(embed_dim=128,
                #                                                 grid=np.concatenate([mix_row, mix_clo], axis=0))
                # pos_emb = torch.tensor(pos_emb, dtype=torch.float32).to(self.device)
                # mix_pos_emb = torch.tensor(mix_pos_emb, dtype=torch.float32).to(self.device)
                # all_pos_emb = torch.cat([pos_emb, pos_emb, pos_emb, mix_pos_emb]).to(self.device)
                MIX_seed = np.random.randint(10, 9999, size=1)[0]
                im_mix, mix_randind, mix_lam = mixup(torch.cat([im_w, im_q, im_k]), alpha=1.0, seed=MIX_seed)
                # all_gt_lab = lab.repeat(1, 6).squeeze()
                # mix_gt_lab = lab.repeat(1, 3).squeeze()
                # mix_gt_lab = torch.index_select(mix_gt_lab, 0, mix_randind)
                # all_gt_lab[im_mix.shape[0]:] = mix_gt_lab

                x = torch.cat([im_w, im_q, im_k, im_mix])
                # x = x.to(self.device)
                # x = self.netbridge.forward_from_embeddings(self.netbridge.encode_patches(x, self._wave_target)).flatten(2).transpose(1, 2)
                x_q = x  # + all_pos_emb
                q_logits = self.netC_R(x_q)

                # q_pro = self.netprojector(x_q.clone())
                # graph SAGE process
                q_pro_w = self.netSAGE(nodes_batch)
                q_pro_q = self.netSAGE.forward_aug1(nodes_batch)
                q_pro_k = self.netSAGE.forward_aug2(nodes_batch)

                # cluster
                train_features = q_pro_w.detach().cpu().numpy()
                if np.isnan(train_features).any():
                    train_features = np.nan_to_num(train_features)
                train_features_q = q_pro_q.detach().cpu().numpy()
                if np.isnan(train_features_q).any():
                    train_features_q = np.nan_to_num(train_features_q)
                train_features_k = q_pro_k.detach().cpu().numpy()
                if np.isnan(train_features_k).any():
                    train_features_k = np.nan_to_num(train_features_k)

                # Km_model = KMeans(init='random', n_clusters=self.rt_class)
                # Km_model.fit(q_pro_w.detach().cpu().numpy())
                
                _warm = (CFG_KM_WARM and self._km_prev is not None
                         and self._km_prev.shape == (self.rt_class, train_features.shape[1])
                         and np.isfinite(self._km_prev).all())
                if _warm:
                    Km_model = KMeans(init=self._km_prev, n_clusters=self.rt_class, n_init=1,
                                      max_iter=1000, random_state=randomstate)
                else:
                    Km_model = KMeans(init='k-means++', n_clusters=self.rt_class, max_iter=1000,
                                      random_state=randomstate)
                # Km_model = CommonNNClustering(eps=0.5, min_samples=5)

                # Km_model = CLARA(n_clusters=self.rt_class, max_iter=1000, random_state=MIX_seed+1)
                Km_model.fit(train_features)
##########################################################
                km_center = Km_model.cluster_centers_
                if CFG_KM_WARM:
                    if _warm:
                        # centroid movement between consecutive fits; meaningful
                        # ONLY under warm start, where ids are comparable.
                        self._km_shift.append(
                            float(np.linalg.norm(km_center - self._km_prev, axis=1).mean()))
                    else:
                        self._km_cold += 1
                    self._km_prev = np.array(km_center, dtype=np.float64, copy=True)
                # q_pro_* carry grad; train_features_* are their detached
                # numpy copies, still used for the K-Means fit/predict below.
                # Passing the TENSORS is what gives ent_loss/ne_loss a gradient
                # path back to netSAGE -- see genlogits().
                q_logits_w = self.genlogits(q_pro_w, km_center)
                q_logits_q = self.genlogits(q_pro_q, km_center)
                q_logits_k = self.genlogits(q_pro_k, km_center)

                prad_lab = Km_model.predict(train_features)
                prad_lab_q = Km_model.predict(train_features_q)
                prad_lab_k = Km_model.predict(train_features_k)

                C_r = metrics.confusion_matrix(gt_b, prad_lab)
                ######## label change
                Changelist = self.get_changelist(C_r)
                # print('change list:', Changelist)
                index_store = []
                class_num = self.rt_class
                for ind_i in range(class_num):
                    ind_cla = np.where(prad_lab == ind_i)[0]
                    index_store.append(ind_cla)
                for ind_i in range(class_num):
                    ind_cla = index_store[Changelist[ind_i]]
                    prad_lab[ind_cla] = ind_i
                C_r = metrics.confusion_matrix(gt_b, prad_lab)
                #################
                AA = np.diag(C_r) / np.sum(C_r, 1, dtype=float)
                AA_r = np.mean(AA, 0)

                correct = np.sum(gt_b.numpy() == prad_lab)
                acc = correct / len(gt_b) * 100
                # print('acc:', acc)
                kappa = metrics.cohen_kappa_score(gt_b, prad_lab)



                best_acc, best_aa, best_ma = acc, AA_r, C_r
                best_epoch, best_aalist, best_epo_index, best_ka = epoch, AA, epo_index, kappa
                pickle.dump(Km_model, open(self.save_dir+'/best_km_'+str(Iter)+'.pkl', 'wb'))
                torch.save(self.netSAGE.state_dict(), self.save_dir+'/best_GSAGE_'+str(Iter)+'.pth')
                # ====================================================================


                self.writer.add_scalar('acc/OA', acc, int(epoch * 26 + epo_index))
                self.writer.add_scalar('acc/AA', AA_r, int(epoch * 26 + epo_index))
                self.writer.add_scalar('acc/Ka', kappa, int(epoch * 26 + epo_index))

                graph_loss = self.unsupervised_loss.get_loss_sage(q_pro_w, nodes_batch)
#########################################################################################
                # q_pro_mix, mix_randind_q, mix_lam_q = mixup(torch.cat([q_pro_w, q_pro_q, q_pro_k]), alpha=1.0, seed=MIX_seed)
                q_pro_mix = torch.cat([q_pro_w, q_pro_q, q_pro_k])
                q_pro_mix = q_pro_mix[mix_randind]
                # q_log_mix, mix_randind_log, mix_lam_log = mixup(torch.cat([q_logits_w, q_logits_q, q_logits_k]), alpha=1.0, seed=MIX_seed)
                q_log_mix = torch.cat([q_logits_w, q_logits_q, q_logits_k])
                q_log_mix = q_log_mix[mix_randind]
                prad_lab = torch.tensor(prad_lab).long().to(self.device)
                prad_lab_q = torch.tensor(prad_lab_q).long().to(self.device)
                prad_lab_k = torch.tensor(prad_lab_k).long().to(self.device)
                # q_lab_mix, mix_randind_lab, mix_lam_lab = mixup(torch.cat([prad_lab, prad_lab_q, prad_lab_k]), alpha=1.0, seed=MIX_seed)
                q_lab_mix = torch.cat([prad_lab, prad_lab_q, prad_lab_k])
                q_lab_mix = q_lab_mix[mix_randind]
                self.pseudo_labels = torch.cat([prad_lab, prad_lab_q, prad_lab_k, q_lab_mix])
                self.pseudo_labels = self.label_project(self.pseudo_labels)

                contrastive_loss = self.loss(q_pro_q, q_pro_k)
                confidences = torch.zeros([self.pseudo_labels.shape[0], ])
   
                cls_loss1, cls_loss2, align_loss = self.forward_cls_loss(self.pseudo_labels[:gt_b.shape[0]], confidences, q_pro_w,
                                                                         q_logits_w,
                                                                         q_logits_q,
                                                                         q_logits_k,
                                                                         q_log_mix,
                                                                         q_pro_mix,
                                                                         mix_randind,
                                                                         mix_lam,
                                                                         )
                # forward_reg_loss
                ent_loss, ne_loss = self.forward_reg_loss(torch.cat([q_logits_q, q_logits_k, q_log_mix]))

                loss = (CFG_LAMBDA1 * graph_loss
                        + contrastive_loss
                        + CFG_L2_ENT * ent_loss
                        + CFG_L2_NE * ne_loss)
                loss.backward()
                nn.utils.clip_grad_norm_(self.netSAGE.parameters(), 5)
                self.optSAGE.step()
                self.optSAGE.zero_grad()
                self.netSAGE.zero_grad()


#################### test and save load
        # best_* are the FINAL loop counters and the FINAL batch's metrics, not
        # maxima: the selection guard was removed (README fix #4, keep the last
        # iterate), so every `best_*` variable is overwritten unconditionally on
        # all Epoch x 20 iterations. Not printed -- the reported numbers come
        # from the full-scene evaluation below.
        _last_nodes_batch = np.asarray(nodes_batch)

        if CFG_KM_WARM:
            # Label-free diagnostic. Under warm start the cluster ids are stable
            # across steps, so the per-step centroid movement is meaningful: it
            # should shrink as the embedding settles. Cold starts should be 1
            # (the very first fit) -- more means the fallback kept firing.
            _sh = np.asarray(self._km_shift, dtype=float)
            if _sh.size:
                _tail = _sh[-min(20, _sh.size):]
                print(f'[km] warm fits={_sh.size}  cold starts={self._km_cold}  '
                      f'mean centroid shift={_sh.mean():.4f}  '
                      f'first 20={_sh[:min(20, _sh.size)].mean():.4f}  '
                      f'last 20={_tail.mean():.4f}', flush=True)
            else:
                print(f'[km] warm start requested but never applied '
                      f'(cold starts={self._km_cold})', flush=True)

        print('test---------------------------------------')
        model = GraphSage(self.GCN_layers, 128, 64, fea, self.adj_lists, self.device)
        model.load_state_dict(torch.load(self.save_dir+'/best_GSAGE_'+str(Iter)+'.pth'))
        kmmodel = pickle.load(open(self.save_dir+'/best_km_'+str(Iter)+'.pkl', "rb"))
        model.to(self.device)
        model.eval()
        embs_batch = model(train_nodes)
        test_embs = embs_batch.detach().cpu().numpy()
        if np.isnan(test_embs).any():
            test_embs = np.nan_to_num(test_embs)
        prad_test = kmmodel.predict(test_embs)
        gt_test = gt[train_nodes]
        C_r = metrics.confusion_matrix(gt_test, prad_test)
        # print('ori C_r:')
        # print(C_r)
        Changelist = self.get_changelist(C_r)
        # print('change list:', Changelist)
        index_store = []
        class_num = self.rt_class
        for ind_i in range(class_num):
            ind_cla = np.where(prad_test == ind_i)[0]
            index_store.append(ind_cla)
        for ind_i in range(class_num):
            ind_cla = index_store[Changelist[ind_i]]
            prad_test[ind_cla] = ind_i
        C_r = metrics.confusion_matrix(gt_test, prad_test)
        # print('new C-r:')
        # print(C_r)

        _gt_np = gt_test.numpy()

        def _remap_and_score(pred_raw, tag):
            """Hungarian remap + metrics, identical for both decodings."""
            pred = np.array(pred_raw, copy=True)
            _C0 = metrics.confusion_matrix(gt_test, pred)
            _chg = self.get_changelist(_C0)
            _store = [np.where(pred == _i)[0] for _i in range(class_num)]
            for _i in range(class_num):
                pred[_store[_chg[_i]]] = _i
            _C = metrics.confusion_matrix(gt_test, pred)
            _AA = np.diag(_C) / np.sum(_C, 1, dtype=float)
            return dict(tag=tag, pred=pred, C=_C, AA=_AA,
                        AA_r=float(np.mean(_AA, 0)),
                        acc=100.0 * np.sum(_gt_np == pred) / len(gt_test),
                        kappa=metrics.cohen_kappa_score(gt_test, pred))

        _km_all = KMeans(init='k-means++', n_clusters=self.rt_class,
                         max_iter=1000, random_state=randomstate)
        _km_all.fit(test_embs)
    
        _base_AA = np.diag(C_r) / np.sum(C_r, 1, dtype=float)
        _parts = {
            'last_batch': dict(
                tag='last-batch + argmin', pred=prad_test, C=C_r, AA=_base_AA,
                AA_r=float(np.mean(_base_AA, 0)),
                acc=100.0 * np.sum(_gt_np == prad_test) / len(gt_test),
                kappa=metrics.cohen_kappa_score(gt_test, prad_test)),
            'all_nodes': _remap_and_score(_km_all.predict(test_embs),
                                          'refit-all + argmin'),
        }
        # Every reported figure must be derivable from the matrix printed next
        # to it. Cheap, and it would have caught exactly the bug above.
        for _k, _pt in _parts.items():
            _d = 100.0 * np.trace(_pt['C']) / np.sum(_pt['C'])
            assert abs(_d - _pt['acc']) < 0.01, (
                f"{_k}: OA {_pt['acc']:.4f} disagrees with its confusion "
                f"matrix ({_d:.4f})")
            _r = np.diag(_pt['C']) / np.sum(_pt['C'], 1, dtype=float)
            assert np.allclose(_r, _pt['AA'], atol=1e-9), (
                f"{_k}: per-class recall disagrees with its confusion matrix")

        # ---- comparison first, so the reported block reads last ----------
        # The comparison is whichever decode is NOT selected.
        _fit_on = {'last_batch': f'K-Means fit on {len(_last_nodes_batch)}/{len(gt)} nodes',
                   'all_nodes': f'K-Means refit on all {len(gt)} nodes'}
        _other = 'all_nodes' if CFG_S2_FINAL_KMEANS == 'last_batch' else 'last_batch'
        _cmp = _parts[_other]
        print(f"\n--- COMPARISON ONLY: {_cmp['tag']} ({_fit_on[_other]}) ---")
        print('[cmp C_r]'); print(_cmp['C'])
        self._occupancy(_cmp['C'], _cmp['tag'])
        print(f"[cmp] R_task  OA {_cmp['acc']:.2f}  AA {100 * _cmp['AA_r']:.2f}  "
              f"kappa {100 * _cmp['kappa']:.4f}  ({_cmp['tag']}, not reported)")
        print(f"[cmp] per-class {_cmp['tag']}  (not reported) "
              f"{np.round(100 * _cmp['AA'], 2).tolist()}")
        print('--- end comparison ---\n')

        _sel = _parts[CFG_S2_FINAL_KMEANS]
        prad_test = _sel['pred']
        C_r, AA, AA_r = _sel['C'], _sel['AA'], _sel['AA_r']
        acc, kappa = _sel['acc'], _sel['kappa']
        print(f"[R] final partition: {_sel['tag']} "
              f"({_fit_on[CFG_S2_FINAL_KMEANS]}; config.S2_FINAL_KMEANS='{CFG_S2_FINAL_KMEANS}')")
        print('[final C_r]'); print(C_r)
        self._occupancy(C_r, 'final test (all R nodes)')
        print(f"[R] per-class {_sel['tag']}  "
              f"{np.round(100 * AA, 2).tolist()}")

        # gen output
        out_lab = self.project2RT(torch.tensor(prad_test)).numpy()
        fin_lab = np.zeros_like(out_lab)
        for i in range(len(train_nodes)):
            fin_lab[train_nodes[i]] = out_lab[i]

        return acc, AA_r, AA, fin_lab, best_epoch, best_epo_index


    def genlogits(self, data, center):

        if not torch.is_tensor(data):
            data = torch.as_tensor(data, device=self.device)
        data = torch.nan_to_num(data)
        cen = torch.as_tensor(center, dtype=data.dtype, device=data.device)

        dist_ma = torch.cdist(data, cen,
                              compute_mode='donot_use_mm_for_euclid_dist')

        # PHASE 2. The previous form -- global min/max normalise, then exp(-d),
        # then F.softmax downstream -- returned values in ~[0.37, 1.0] whose
        # softmax is indistinguishable from uniform. Measured at the observed
        # embedding scale (std 2.7e-2 over 64 dims): entropy 1.7803 against
        # log(6) = 1.7918. L_reg therefore sat at its own optimum with
        # negligible gradient even after the term was given a gradient path.
        # A Student-t/DEC kernel is no better here (1.7911) -- the flatness is
        # caused by the SCALE of the distances, not the kernel shape.
        #
        # Dividing by each row's spread across centroids is scale-free, so it
        # stays calibrated as the embedding grows during fine-tuning. Measured
        # entropy 1.0197.
        #
        # Returns LOG-probabilities: forward_reg_loss applies F.softmax to this,
        # so softmax(log q) == q exactly. Returning q itself would be squashed a
        # second time, which is the bug this replaces.
        row_scale = dist_ma.std(dim=1, keepdim=True).clamp(min=1e-12) * CFG_TAU
        return torch.log_softmax(-dist_ma / row_scale, dim=1)

    def matrix_zero(self, ma, row, clo):
        ma[row, :] = 0
        ma[:, clo] = 0
        return ma

    @staticmethod
    def _occupancy(C_r, tag):
        """
        Cluster occupancy from a confusion matrix: column sums are the number
        of samples assigned to each cluster. Permutation-invariant, so it does
        not matter whether C_r is pre- or post-Changelist.
        """
        import numpy as _np
        occ = _np.asarray(C_r).sum(axis=0)
        tot = int(occ.sum())
        share = 100.0 * occ.max() / tot if tot else float('nan')
        print(f'[occupancy] {tag}: {occ.tolist()}  n={tot}  '
              f'largest={share:.1f}%  empty={int((occ == 0).sum())}', flush=True)

    def get_changelist(self, C_r):
        """
        Match K-Means cluster ids to true R-slots on the confusion matrix.

        CONTRACT (unchanged, relied on by both call sites):
            Changelist[i] = the CLUSTER ID whose members should be relabelled
                            to true slot i.
        so the caller's `index_store[Changelist[i]] -> prad[...] = i` is valid.

        C_r[row, col] = count of true-slot `row` samples landing in cluster
        `col`, so this is the standard clustering-accuracy (Kuhn-Munkres)
        assignment named in config.ZS_ASSIGN, and the same solver already used
        for rt_s2t_list in test(). It replaces a greedy argsort loop with two
        defects: picks cascaded, and the loop stopped on `num_max == 0`,
        leaving any slot whose mass sat entirely under an already-claimed
        column unassigned -- those were then filled from `rest_cla` in
        ARBITRARY order.

        NOTE: this maximises TOTAL AGREEMENT, i.e. it is OA-optimal, not
        AA-optimal. AA is read off the same assignment; say so when reporting.

        Does not mutate C_r (the old matrix_zero() did; both call sites happened
        to recompute afterwards, but do not rely on that).
        """
        cm = np.asarray(C_r)
        rows, cols = linear_sum_assignment(-cm)
        Changelist = [-1] * self.rt_class
        for r, c in zip(rows, cols):
            Changelist[int(r)] = int(c)          # plain int: indexes a list
        assert -1 not in Changelist, Changelist
        assert sorted(Changelist) == list(range(self.rt_class)), Changelist
        # print(Changelist)   # noisy: fires on every remap
        return Changelist

    def fintuning_save(self, test_features, features, clean_labels):
        # data save
        save_path = self.save_dir
        mat_name = 'stage2_%s.mat' % (str(self.best_rt_acc))
        sio.savemat(os.path.join(save_path, mat_name),
                    {'test_features': test_features.cpu().detach().numpy(),
                     'features': features.cpu().detach().numpy(),
                     'clean_labels': clean_labels.cpu().detach().numpy()})
        # model save
        model_names = ['G_D', 'G_T', 'D_D', 'FS', 'C_R', 'C_IR', 'projector']
        for name in model_names:
            if isinstance(name, str):
                save_filename = 'stage2_%s_%s.pth' % (str(self.best_rt_acc), name)
                save_dir = os.path.join(save_path, save_filename)
                net = getattr(self, 'net' + name)
                if self.device != torch.device('cpu'):
                    # torch.save(net.module.cpu().state_dict(), save_path)
                    torch.save(net.cpu().state_dict(), save_dir)
                    net.to(self.device)
                else:
                    torch.save(net.cpu().state_dict(), save_dir)

    def fintuning_saveload(self, best_rt_acc, strict=True, verbose=True):
        """
        Reload a STAGE 2 snapshot ('stage2_<acc>_<name>.pth' + a .mat of cached
        features). Distinct from load_networks(), which reads the Stage 1
        handoff ('stage1<iter>__<name>.pth').

        CURRENTLY UNREACHABLE. Nothing in run_stage1.py, run_stage2.py or this
        module calls it -- verified by grep across the repo. It is kept rather
        than deleted because it is upstream-derived, but note that the strict
        block below was, until now, the ONLY copy of that logic in the file:
        it had been pasted here instead of into load_networks(), where the
        `strict` parameter actually lives. In this scope `strict` resolved as an
        unbound global (confirmed via symtable), so the block could only ever
        have raised NameError. Two further defects came with it: _load_report
        was read without being initialised, and the local `model_names` below
        was dead -- the loop iterates self.model_names.
        """
        # data load
        save_path = self.save_dir
        mat_name = 'stage2_%s.mat' % (best_rt_acc)
        data = sio.loadmat(os.path.join(save_path, mat_name))
        self.fintuning_test_features = data['test_features']
        self.fintuning_features = data['features']
        self.fintuning_clean_labels = data['clean_labels']

        # model load
        self._load_report = {}          # was read without ever being initialised
        for name in self.model_names:
            if name == 'D_D':
                continue
            load_filename = 'stage2_%s_%s.pth' % (best_rt_acc, name)
            load_path = os.path.join(save_path, load_filename)
            net = getattr(self, 'net' + name)

            if not os.path.exists(load_path):
                self._load_report[name] = 'missing'
                if strict:
                    raise FileNotFoundError(
                        f"Checkpoint missing: {load_path}\n"
                        f"Stage 2 cannot run without Stage 1 weights -- continuing would "
                        f"evaluate a randomly-initialised model and report it as a result. "
                        f"Pass strict=False only for a deliberate random-init control.")
                print(load_path, "not exists")
                continue
            _before = torch.cat([p.detach().flatten() for p in net.parameters()]).clone() \
                if any(True for _ in net.parameters()) else None

            # if isinstance(net, torch.nn.DataParallel):
            #     net = net.module
            state_dict = torch.load(load_path, map_location=str(self.device))
            if hasattr(state_dict, '_metadata'):
                del state_dict._metadata

            net.load_state_dict(state_dict)
            if _before is not None:
                _after = torch.cat([p.detach().flatten() for p in net.parameters()])
                self._load_report[name] = 'loaded' if not torch.equal(_before, _after) \
                    else 'loaded-identical'
            else:
                self._load_report[name] = 'loaded-noparams'

    def fintuning_test(self, test_loader):
        test_features, test_cluster_labels, test_labels = self.extract_features(test_loader)
        test_pred_labels = torch.argmax(test_cluster_labels, dim=1)
        test_pred_labels = self.label_project(test_pred_labels)
        test_acc = (test_labels == test_pred_labels).float().mean()
        print('test_acc ', test_acc)

        from .utils.knn_monitor import knn_predict
        # self.fintuning_test_features = data['test_features']
        # self.fintuning_features = data['features']
        # self.fintuning_clean_labels = data['clean_labels']
        knn_labels = knn_predict(self.fintuning_test_features, self.fintuning_features, self.fintuning_clean_labels,  # rt_s_lab
                                 classes=self.rt_class, knn_k=100, knn_t=0.1)[:, 0]
        knn_acc = (test_labels == knn_labels).float().mean().cpu().detach().numpy()
        print('knn_acc ', knn_acc)

        return test_acc, test_pred_labels.cpu().detach().numpy(), knn_acc, knn_labels.cpu().detach().numpy()

    def extract_features(self, testloader):
        models = [self.netbridge, self.netG_D, self.netG_T, self.netFS, self.netC_R, self.netC_IR, self.netprojector]
        for model in models:
            model.eval()

        res_pred = torch.tensor(np.array([], dtype=np.int64))
        gt_labs = torch.tensor(np.array([], dtype=np.int64))
        pre_fea = torch.tensor(np.array([], dtype=np.int64))


        flag = 0
        for x, y, row, clo in testloader:
            row_bat = row[np.newaxis, :]
            clo_bat = clo[np.newaxis, :]
            pos_emb = get_2d_sincos_pos_embed_from_grid(embed_dim=128, grid=np.concatenate([row_bat, clo_bat], axis=0))
            pos_emb = torch.tensor(pos_emb, dtype=torch.float32).to(self.device)

            x = x.to(self.device)
            x = self.netbridge.forward_from_embeddings(self.netbridge.encode_patches(x, self._wave_target)).flatten(2).transpose(1, 2)
            f_ci, f_di = self.netG_D(x), self.netG_T(x)
            feat = self.netFS(f_ci, f_di).flatten(1) + pos_emb  # flatten(1): keeps dim 0 on a 1-sample batch

            p_pro = self.netprojector(feat)
            pred = self.netC_R(feat)
            # p_lab = torch.argmax(pred, dim=1)

            if flag == 0:
                res_pred = pred#.cpu().detach().numpy()
                gt_labs = y#.cpu().detach().numpy()
                pre_fea = p_pro#.cpu().detach().numpy()
                flag = 1
            else:
                # res_pred = np.concatenate((res_pred, pred.cpu().detach().numpy()), axis=0)
                # gt_labs = np.concatenate((gt_labs, y.cpu().detach().numpy()), axis=0)
                # pre_fea = np.concatenate((pre_fea, p_pro.cpu().detach().numpy()), axis=0)
                res_pred = torch.cat([res_pred, pred], dim=0)
                gt_labs = torch.cat([gt_labs, y], dim=0)
                pre_fea = torch.cat([pre_fea, p_pro], dim=0)

        # label change
        r_index = []
        for in_lab in range(len(self.rt_list)):
            ind_i = torch.where(gt_labs == self.rt_list[in_lab])[0]
            r_index.append(ind_i)
        for in_lab in range(len(self.rt_list)):
            ind_i = r_index[in_lab]
            gt_labs[ind_i] = in_lab

        for model in [self.netC_R, self.netprojector]:
            model.train()

        return pre_fea, res_pred, gt_labs.to(self.device)

    def label_project(self, p_lab):
        index_list, di_index_list = [], []
        for la_i in range(self.rt_class):
            ind_i = torch.where(p_lab == la_i)[0]
            index_list.append(ind_i)

        for la_i in range(len(self.rt_list)):
            ind_i = index_list[la_i]
            p_lab[ind_i] = int(self.rt_s2t_list[la_i])
        return p_lab

    def project2RT(self, p_lab):
        index_list, di_index_list = [], []
        for la_i in range(self.rt_class):
            ind_i = torch.where(p_lab == la_i)[0]
            index_list.append(ind_i)

        for la_i in range(len(self.rt_list)):
            ind_i = index_list[la_i]
            p_lab[ind_i] = int(self.rt_list[la_i])
        return p_lab

    def forward_cls_loss(self,
                         pseudo_labels, confidences, q_w, w_logits,
                         q_logits1, q_logits2, mix_logits,
                         q_mix, mix_randind, mix_lam):
#############################################
        # with torch.no_grad():
        labels = pseudo_labels.to(self.device)
        confidences = confidences.unsqueeze(1)[0:q_w.shape[0]].to(self.device)

        targets_onehot_noise = F.one_hot(labels, self.num_cluster).float().cuda()
        w_prob = F.softmax(w_logits.detach(), dim=1)
        q_prob1 = F.softmax(q_logits1.detach(), dim=1)
        q_prob2 = F.softmax(q_logits2.detach(), dim=1)

        # targets_mix_corrected = (w_prob + q_prob1 + q_prob2) / 3.

        def comb(p1, p2, lam):
            return (1 - lam) * p1 + lam * p2

        mix_lam = mix_lam.to(self.device)
        targets_corrected1 = comb(q_prob2, targets_onehot_noise, confidences * self.scale1)
        targets_corrected2 = comb(q_prob1, targets_onehot_noise, confidences * self.scale1)
        targets_mix_corrected = comb((q_prob1 + q_prob2) * 0.5, targets_onehot_noise, confidences * self.scale2)
        targets_mix_corrected = targets_mix_corrected.repeat((q_mix.size(0) // q_logits1.size(0), 1))
        targets_mix_corrected = comb(targets_mix_corrected[mix_randind], targets_mix_corrected, mix_lam)

        targets_mix_noise = targets_onehot_noise.repeat((q_mix.size(0) // q_logits1.size(0), 1))
        targets_mix_noise = comb(targets_mix_noise[mix_randind], targets_mix_noise, mix_lam)
#######################################
        proto = self.prototypes.detach().T.to(self.device)
        align_logits = q_mix.mm(proto) / self.T

        def CE(logits, targets):
            return - (targets * F.log_softmax(logits, dim=1)).sum(-1).mean()

        if self.warmup:
            cls_loss1 = F.cross_entropy(q_logits1, labels) + \
                        F.cross_entropy(q_logits2, labels)
            cls_loss2 = CE(mix_logits, targets_mix_noise)
            align_loss = CE(align_logits, targets_mix_noise)
        else:
            # align_loss_mix = targets_mix_corrected
            align_loss = CE(align_logits, targets_mix_corrected)
            cls_loss1 = CE(q_logits1, targets_corrected1) + \
                        CE(q_logits2, targets_corrected2)
            cls_loss2 = CE(mix_logits, targets_mix_corrected)

        return cls_loss1, cls_loss2, align_loss

    def forward_reg_loss(self, pred_logits):
        pred_softmax = F.softmax(pred_logits, dim=1)
        ent_loss = - (pred_softmax * F.log_softmax(pred_logits, dim=1)).sum(dim=1).mean()
        prob_mean = pred_softmax.mean(dim=0)
        ne_loss = (prob_mean * prob_mean.log()).sum()
        return ent_loss, ne_loss


    def get_current_loss(self):
        losses = {}
        for k in self.losses:
            losses[k] = self.losses[k] / self.counts[k]
        return losses

    def save_networks(self, epoch, iter):
        for name in self.model_names:
            if isinstance(name, str):
                # save_filename = 'stage1%s_%s__%s.pth' % (iter, epoch, name)
                save_filename = 'stage1%s__%s.pth' % (iter, name)
                save_path = os.path.join(self.save_dir, save_filename)
                net = getattr(self, 'net' + name)

                if self.device != torch.device('cpu'):
                    # torch.save(net.module.cpu().state_dict(), save_path)
                    torch.save(net.cpu().state_dict(), save_path)
                    net.to(self.device)
                else:
                    torch.save(net.cpu().state_dict(), save_path)


    def load_networks(self, iter, path=None, s2t=None, strict=True, verbose=True):
        """
        Stage 1 -> Stage 2 handoff. Upstream printed "not exists" and continued
        on a missing file, so a Stage 2 run with no checkpoints completed on
        random weights and printed an accuracy indistinguishable from a real
        one. strict=True (default) raises instead. Records self._load_report so
        verify_checkpoint_loaded() can assert the handoff without running the
        model. Discriminators are skipped: Stage 2 never uses them.
        """
        self._load_report = {}
        for name in self.model_names:
            if name in CFG_ADV_DISCRIMINATORS:    # D_D + this mode's f_di D(s)
                self._load_report[name] = 'skipped'
                continue
            # elif name == 'projector':
            #     load_filename = '%s_net_%s.pth' % (epoch, 'C_R')
            else:
                load_filename = 'stage1%s__%s.pth' % (iter, name)
            if path is None:
                load_path = os.path.join(self.save_dir, load_filename)
            else:
                load_path = os.path.join(path, load_filename)

            net = getattr(self, 'net' + name)

            # STRICT CHECK -- this block used to live in fintuning_saveload(),
            # where `strict` is not in scope (symtable resolves it as an unbound
            # global) and which is never called. So load_networks accepted
            # strict=True, documented "raises instead", and then fell through to
            # a bare `continue`. Combined with the missing 'loaded' bookkeeping
            # below, _load_report ended up as {D_D:skipped, D_R:skipped,
            # D_IR:skipped} and verify_checkpoint_loaded() printed
            # "handoff OK | 0 modules populated" against an EMPTY directory.
            if not os.path.exists(load_path):
                self._load_report[name] = 'missing'
                if strict:
                    raise FileNotFoundError(
                        f"Checkpoint missing: {load_path}\n"
                        f"Stage 2 cannot run without Stage 1 weights -- continuing would "
                        f"evaluate a randomly-initialised model and report it as a result. "
                        f"Pass strict=False only for a deliberate random-init control.")
                if verbose:
                    print(load_path, "not exists")
                continue

            # Snapshot before/after so the report can distinguish "a file was
            # read" from "the weights actually changed". A checkpoint that
            # deserialises but leaves every parameter bit-identical means the
            # file was written from an untrained model -- load_state_dict
            # reports success either way.
            _before = torch.cat([p.detach().flatten() for p in net.parameters()]).clone() \
                if any(True for _ in net.parameters()) else None

            # if isinstance(net, torch.nn.DataParallel):
            #     net = net.module
            state_dict = torch.load(load_path, map_location=str(self.device))
            if hasattr(state_dict, '_metadata'):
                del state_dict._metadata

            net.load_state_dict(state_dict)

            if _before is not None:
                _after = torch.cat([p.detach().flatten() for p in net.parameters()])
                self._load_report[name] = 'loaded' if not torch.equal(_before, _after) \
                    else 'loaded-identical'
            else:
                self._load_report[name] = 'loaded-noparams'

        if verbose:
            _n = sum(1 for v in self._load_report.values()
                     if v in ('loaded', 'loaded-noparams'))
            print(f"[WGCA-CDZS] load_networks: {_n} loaded, "
                  f"{sum(1 for v in self._load_report.values() if v == 'skipped')} skipped, "
                  f"{sum(1 for v in self._load_report.values() if v == 'missing')} missing")
        return self._load_report

    def set_requires_grad(self, nets, requires_grad=False):
        """Set requies_grad=False for all the networks to avoid unnecessary computations
        Parameters:
            nets (network list)   -- a list of networks
            requires_grad (bool)  -- whether the networks require gradients or not
        """
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad

    def update_learning_rate(self):
        for scheduler in self.schedulers:
            if self.lr_policy == 'plateau':
                pass
            else:
                scheduler.step()

        lr = self.optimizers[0].param_groups[0]['lr']
        print('learning rate = %.7f' % lr)

    # NOTE: test_withoupos() removed here. It was never called anywhere in the
    # repository, and carried its own copies of two defects fixed in test():
    # the IR_di metric that discarded the remapped di_lab, and target
    # prototypes built by indexing self.T_r_labels for the zero-shot classes.
    # A dead, leaky duplicate of the eval path invites someone to call it.

def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb    # batchsize * fea_dim


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb

def mixup(input, alpha=1.0, seed=123):
    bs = input.size(0)
    torch.manual_seed(seed)
    randind = torch.randperm(bs).to(input.device)  # 将0~n-1（包括0和n-1）随机打乱后获得的数字序列
    # beta = torch.distributions.beta.Beta(alpha, alpha)
    # lam = beta.sample([bs]).to(input.device)
    # import numpy as np
    np.random.seed(seed)
    lam = np.random.beta(alpha, alpha)  # beta 分布
    lam = torch.ones_like(randind).float() * lam
    lam = torch.max(lam, 1. - lam)
    lam_expanded = lam.view([-1] + [1] * (input.dim() - 1))
    input = lam_expanded * input + (1. - lam_expanded) * input[randind]
    return input, randind, lam.unsqueeze(1)

if __name__ == '__main__':


    mixup_alpha = 1.0
    im_w = torch.rand([9, 128, 128, 3])
    im_q = torch.rand([9, 128, 128, 3])
    im_k = torch.rand([9, 128, 128, 3])
    im_mix, mix_randind, mix_lam = mixup(torch.cat([im_w, im_q, im_k]), alpha=mixup_alpha)


    cfg = [[]]
    model = ZSDAModel(cfg)
    print('end')
    s_ir_data = torch.tensor(np.random.random([160, 128, 9, 9]), dtype=torch.float)
    s_ir_labels = torch.tensor(np.random.randint(low=0, high=8, size=[160, ]))
    s_r_data = torch.tensor(np.random.random([160, 128, 9, 9]), dtype=torch.float)
    s_r_labels = torch.tensor(np.random.randint(low=0, high=8, size=[160, ]))

    t_ir_data = torch.tensor(np.random.random([160, 200, 9, 9]), dtype=torch.float)
    t_ir_labels = torch.tensor(np.random.randint(low=0, high=8, size=[160, ]))
    t_r_data = torch.tensor(np.random.random([160, 200, 9, 9]), dtype=torch.float)
    t_r_labels = torch.tensor(np.random.randint(low=8, high=16, size=[160, ]))

    model.set_hyper_input(irt_s=s_ir_data, irt_s_lab=s_ir_labels, irt_t=t_ir_data, irt_t_lab=t_ir_labels,
                          rt_s=s_r_data, rt_s_lab=s_r_labels)
    losses = model.update()

    # losses = model.get_current_loss()
    model.update_learning_rate()

    accuracy, di_accuracy = model.test(t_r_data, t_r_labels)