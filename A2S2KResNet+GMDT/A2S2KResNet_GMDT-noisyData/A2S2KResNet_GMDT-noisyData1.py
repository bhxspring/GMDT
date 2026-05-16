#!/usr/bin/env python
# coding: utf-8

# # Imports

import argparse
import collections
import math
import os
import random
import time
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn import metrics, preprocessing
from sklearn.decomposition import PCA
import geniter
import record
import torch_optimizer as optim2
import Utils
from torchsummary import summary

# ========== MODIFICATION: Import GMDT  ==========
from module_GMDT import *
# ========== END MODIFICATION 1 ==========


def set_all_seeds(seed):
    """Set all random seeds for complete reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    os.environ['PYTHONHASHSEED'] = str(seed)


# # Setting Params

parser = argparse.ArgumentParser(description='Training for HSI')
parser.add_argument(
    '-d', '--dataset', dest='dataset', default='IN', help="Name of dataset.")
parser.add_argument(
    '-o', '--optimizer', dest='optimizer', default='adam', help="Name of optimizer.")
parser.add_argument(
    '-e', '--epoch', type=int, dest='epoch', default=200, help="No of epoch")
parser.add_argument(
    '-i', '--iter', type=int, dest='iter', default=3, help="No of iter")
parser.add_argument(
    '-p', '--patch', type=int, dest='patch', default=4, help="Length of patch")
parser.add_argument(
    '-k', '--kernel', type=int, dest='kernel', default=24, help="Length of kernel")
parser.add_argument(
    '-vs', '--valid_split', type=float, dest='valid_split',
    default=0.9, help="Percentage of validation split.")

# ========== MODIFICATION: Add GMDT-specific parameters ==========
parser.add_argument(
    '--min_samples_split_list', type=str, dest='min_samples_split_list', 
    default='2,5,10,15,20',
    help="Comma-separated list of min_samples_split values")
# ========== END MODIFICATION ==========

# ========== MODIFICATION: Add noise parameters ==========
parser.add_argument(
    '--noise_type', dest='noise_type', default='none',
    choices=['none', 'gaussian'],
    help="Type of noise to add to the data")
parser.add_argument(
    '--noise_level', type=float, dest='noise_level', default=0.05,
    help="Noise level/intensity (0 to 1)")
# ========== END MODIFICATION ==========

args = parser.parse_args()

PARAM_DATASET = args.dataset
PARAM_EPOCH = args.epoch
PARAM_ITER = args.iter
PATCH_SIZE = args.patch
PARAM_VAL = args.valid_split
PARAM_OPTIM = args.optimizer
PARAM_KERNEL_SIZE = args.kernel

# ========== MODIFICATION: Parse GMDT hyperparameters ==========
PARAM_MIN_SAMPLES_SPLIT_LIST = [int(x) for x in args.min_samples_split_list.split(',')]
# ========== END MODIFICATION ==========

# # Data Loading
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

seeds = [1331, 1332, 1333, 1334, 1335, 1336, 1337, 1338, 1339, 1340, 1341]
ensemble = 1

global Dataset
dataset = PARAM_DATASET
Dataset = dataset.upper()

# ========== MODIFICATION: Add noise injection function ==========
from noise_utils import add_gaussian_noise
def inject_noise(data, noise_type, noise_level):
    """
    Inject noise into data
    Args:
        data: original data
        noise_type: type of noise
        noise_level: noise intensity
    Returns:
        Data with injected noise
    """
    if noise_type == 'none':
        return data
    print(f"Injecting {noise_type} noise with level={noise_level}")
    if noise_type == 'gaussian':
        return add_gaussian_noise(data, std=noise_level)
# ========== END MODIFICATION ==========

def load_dataset(Dataset, split=0.9):
    data_path = '../1data/'

    if Dataset == 'IN':
        mat_data = sio.loadmat(data_path + 'Indian_pines_corrected.mat')
        mat_gt = sio.loadmat(data_path + 'Indian_pines_gt.mat')
        data_hsi = mat_data['indian_pines_corrected']
        gt_hsi = mat_gt['indian_pines_gt']
        # K = 200
        TOTAL_SIZE = 10249
        VALIDATION_SPLIT = split
        TRAIN_SIZE = math.ceil(TOTAL_SIZE * VALIDATION_SPLIT)

    if Dataset == 'UP':
        uPavia = sio.loadmat(data_path + 'PaviaU.mat')
        gt_uPavia = sio.loadmat(data_path + 'PaviaU_gt.mat')
        data_hsi = uPavia['paviaU']
        gt_hsi = gt_uPavia['paviaU_gt']
        # K = 103
        TOTAL_SIZE = 42776
        VALIDATION_SPLIT = split
        TRAIN_SIZE = math.ceil(TOTAL_SIZE * VALIDATION_SPLIT)

    if Dataset == 'SV':
        SV = sio.loadmat(data_path + 'Salinas_corrected.mat')
        gt_SV = sio.loadmat(data_path + 'Salinas_gt.mat')
        data_hsi = SV['salinas_corrected']
        gt_hsi = gt_SV['salinas_gt']
        # K = 204
        TOTAL_SIZE = 54129
        VALIDATION_SPLIT = split
        TRAIN_SIZE = math.ceil(TOTAL_SIZE * VALIDATION_SPLIT)

    if Dataset == 'KSC':
        SV = sio.loadmat(data_path + 'KSC.mat')
        gt_SV = sio.loadmat(data_path + 'KSC_gt.mat')
        data_hsi = SV['KSC']
        gt_hsi = gt_SV['KSC_gt']
        # K = data_hsi.shape[2]
        TOTAL_SIZE = 5211
        VALIDATION_SPLIT = split
        TRAIN_SIZE = math.ceil(TOTAL_SIZE * VALIDATION_SPLIT)

    if Dataset == 'OHID1':
        uPavia = sio.loadmat(data_path + 'OHID-1_201912_1.mat')
        gt_uPavia = sio.loadmat(data_path + 'OHID-1_201912_1_gt.mat')
        data_hsi = uPavia['data']
        gt_hsi = gt_uPavia['label']
        # K = 32
        TOTAL_SIZE = 245421
        VALIDATION_SPLIT = split
        TRAIN_SIZE = math.ceil(TOTAL_SIZE * VALIDATION_SPLIT)

    if Dataset == 'OHID2':
        uPavia = sio.loadmat(data_path + 'OHID-1_201912_2.mat')
        gt_uPavia = sio.loadmat(data_path + 'OHID-1_201912_2_gt.mat')
        data_hsi = uPavia['data']
        gt_hsi = gt_uPavia['label']
        # K = 32
        TOTAL_SIZE = 245843
        VALIDATION_SPLIT = split
        TRAIN_SIZE = math.ceil(TOTAL_SIZE * VALIDATION_SPLIT)

    # ========== MODIFICATION: Remove PCA, Inject noise ==========
    original_shape = data_hsi.shape
    data_reshaped = data_hsi.reshape(-1, data_hsi.shape[-1])
    data_reshaped = inject_noise(data_reshaped, args.noise_type, args.noise_level)
    data_hsi = data_reshaped.reshape(original_shape)
    # ========== END MODIFICATION ==========

    return data_hsi, gt_hsi, TOTAL_SIZE, TRAIN_SIZE, VALIDATION_SPLIT


data_hsi, gt_hsi, TOTAL_SIZE, TRAIN_SIZE, VALIDATION_SPLIT = load_dataset(
    Dataset, PARAM_VAL)
print(data_hsi.shape)
image_x, image_y, BAND = data_hsi.shape
data = data_hsi.reshape(
    np.prod(data_hsi.shape[:2]), np.prod(data_hsi.shape[2:]))
gt = gt_hsi.reshape(np.prod(gt_hsi.shape[:2]), )
CLASSES_NUM = max(gt)
print('The class numbers of the HSI data is:', CLASSES_NUM)

print('-----Importing Setting Parameters-----')
ITER = PARAM_ITER
PATCH_LENGTH = PATCH_SIZE
lr, num_epochs, batch_size = 0.001, 200, 32
loss = torch.nn.CrossEntropyLoss()

img_rows = 2 * PATCH_LENGTH + 1
img_cols = 2 * PATCH_LENGTH + 1
img_channels = data_hsi.shape[2]
INPUT_DIMENSION = data_hsi.shape[2]
ALL_SIZE = data_hsi.shape[0] * data_hsi.shape[1]
VAL_SIZE = int(TRAIN_SIZE)
TEST_SIZE = TOTAL_SIZE - TRAIN_SIZE

KAPPA = []
OA = []
AA = []
TRAINING_TIME = []
TESTING_TIME = []
ELEMENT_ACC = np.zeros((ITER, CLASSES_NUM))

# ========== MODIFICATION: GMDT ==========
GMDT_OA = []
GMDT_AA = []
GMDT_KAPPA = []
GMDT_TRAINING_TIME = []
GMDT_TESTING_TIME = []
GMDT_ELEMENT_ACC = np.zeros((ITER, CLASSES_NUM))
GMDT_BEST_PARAMS = []  # Store both alpha and min_samples_split
# ========== END MODIFICATION ==========

data = preprocessing.scale(data)
whole_data = data.reshape(data_hsi.shape[0], data_hsi.shape[1], data_hsi.shape[2])
padded_data = np.lib.pad(
    whole_data, ((PATCH_LENGTH, PATCH_LENGTH), (PATCH_LENGTH, PATCH_LENGTH), (0, 0)),
    'constant', constant_values=0)


# # Model (unchanged - same as original)

class ChannelSELayer3D(nn.Module):
    def __init__(self, num_channels, reduction_ratio=2):
        super(ChannelSELayer3D, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        num_channels_reduced = num_channels // reduction_ratio
        self.reduction_ratio = reduction_ratio
        self.fc1 = nn.Linear(num_channels, num_channels_reduced, bias=True)
        self.fc2 = nn.Linear(num_channels_reduced, num_channels, bias=True)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_tensor):
        batch_size, num_channels, D, H, W = input_tensor.size()
        squeeze_tensor = self.avg_pool(input_tensor)
        fc_out_1 = self.relu(
            self.fc1(squeeze_tensor.view(batch_size, num_channels)))
        fc_out_2 = self.sigmoid(self.fc2(fc_out_1))
        output_tensor = torch.mul(
            input_tensor, fc_out_2.view(batch_size, num_channels, 1, 1, 1))
        return output_tensor


class SpatialSELayer3D(nn.Module):
    def __init__(self, num_channels):
        super(SpatialSELayer3D, self).__init__()
        self.conv = nn.Conv3d(num_channels, 1, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_tensor, weights=None):
        batch_size, channel, D, H, W = input_tensor.size()
        if weights:
            weights = weights.view(1, channel, 1, 1)
            out = F.conv2d(input_tensor, weights)
        else:
            out = self.conv(input_tensor)
        squeeze_tensor = self.sigmoid(out)
        output_tensor = torch.mul(input_tensor,
                                  squeeze_tensor.view(batch_size, 1, D, H, W))
        return output_tensor


class ChannelSpatialSELayer3D(nn.Module):
    def __init__(self, num_channels, reduction_ratio=2):
        super(ChannelSpatialSELayer3D, self).__init__()
        self.cSE = ChannelSELayer3D(num_channels, reduction_ratio)
        self.sSE = SpatialSELayer3D(num_channels)

    def forward(self, input_tensor):
        output_tensor = torch.max(
            self.cSE(input_tensor), self.sSE(input_tensor))
        return output_tensor


class ProjectExciteLayer(nn.Module):
    def __init__(self, num_channels, reduction_ratio=2):
        super(ProjectExciteLayer, self).__init__()
        num_channels_reduced = num_channels // reduction_ratio
        self.reduction_ratio = reduction_ratio
        self.relu = nn.ReLU()
        self.conv_c = nn.Conv3d(
            in_channels=num_channels,
            out_channels=num_channels_reduced,
            kernel_size=1,
            stride=1)
        self.conv_cT = nn.Conv3d(
            in_channels=num_channels_reduced,
            out_channels=num_channels,
            kernel_size=1,
            stride=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_tensor):
        batch_size, num_channels, D, H, W = input_tensor.size()
        squeeze_tensor_w = F.adaptive_avg_pool3d(input_tensor, (1, 1, W))
        squeeze_tensor_h = F.adaptive_avg_pool3d(input_tensor, (1, H, 1))
        squeeze_tensor_d = F.adaptive_avg_pool3d(input_tensor, (D, 1, 1))
        final_squeeze_tensor = sum([
            squeeze_tensor_w.view(batch_size, num_channels, 1, 1, W),
            squeeze_tensor_h.view(batch_size, num_channels, 1, H, 1),
            squeeze_tensor_d.view(batch_size, num_channels, D, 1, 1)
        ])
        final_squeeze_tensor = self.sigmoid(
            self.conv_cT(self.relu(self.conv_c(final_squeeze_tensor))))
        output_tensor = torch.mul(input_tensor, final_squeeze_tensor)
        return output_tensor


class eca_layer(nn.Module):
    def __init__(self, channel, k_size=3):
        super(eca_layer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.conv = nn.Conv2d(
            1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w, t = x.size()
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -3)).transpose(
            -1, -3).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


class Residual(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            padding,
            use_1x1conv=False,
            stride=1,
            start_block=False,
            end_block=False,
    ):
        super(Residual, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                stride=stride), nn.ReLU())
        self.conv2 = nn.Conv3d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride)
        if use_1x1conv:
            self.conv3 = nn.Conv3d(
                in_channels, out_channels, kernel_size=1, stride=stride)
        else:
            self.conv3 = None
        if not start_block:
            self.bn0 = nn.BatchNorm3d(in_channels)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.bn2 = nn.BatchNorm3d(out_channels)
        if start_block:
            self.bn2 = nn.BatchNorm3d(out_channels)
        if end_block:
            self.bn2 = nn.BatchNorm3d(out_channels)
        self.ecalayer = eca_layer(out_channels)
        self.start_block = start_block
        self.end_block = end_block

    def forward(self, X):
        identity = X
        if self.start_block:
            out = self.conv1(X)
        else:
            out = self.bn0(X)
            out = F.relu(out)
            out = self.conv1(out)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.conv2(out)
        if self.start_block:
            out = self.bn2(out)
        out = self.ecalayer(out)
        out += identity
        if self.end_block:
            out = self.bn2(out)
            out = F.relu(out)
        return out


class S3KAIResNet(nn.Module):
    def __init__(self, band, classes, reduction):
        super(S3KAIResNet, self).__init__()
        self.name = 'SSRN'
        self.conv1x1 = nn.Conv3d(
            in_channels=1,
            out_channels=PARAM_KERNEL_SIZE,
            kernel_size=(1, 1, 7),
            stride=(1, 1, 2),
            padding=0)
        self.conv3x3 = nn.Conv3d(
            in_channels=1,
            out_channels=PARAM_KERNEL_SIZE,
            kernel_size=(3, 3, 7),
            stride=(1, 1, 2),
            padding=(1, 1, 0))
        self.batch_norm1x1 = nn.Sequential(
            nn.BatchNorm3d(
                PARAM_KERNEL_SIZE, eps=0.001, momentum=0.1, affine=True),
            nn.ReLU(inplace=True))
        self.batch_norm3x3 = nn.Sequential(
            nn.BatchNorm3d(
                PARAM_KERNEL_SIZE, eps=0.001, momentum=0.1, affine=True),
            nn.ReLU(inplace=True))
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.conv_se = nn.Sequential(
            nn.Conv3d(
                PARAM_KERNEL_SIZE, band // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True))
        self.conv_ex = nn.Conv3d(
            band // reduction, PARAM_KERNEL_SIZE, 1, padding=0, bias=True)
        self.softmax = nn.Softmax(dim=1)
        self.res_net1 = Residual(
            PARAM_KERNEL_SIZE,
            PARAM_KERNEL_SIZE, (1, 1, 7), (0, 0, 3),
            start_block=True)
        self.res_net2 = Residual(PARAM_KERNEL_SIZE, PARAM_KERNEL_SIZE,
                                 (1, 1, 7), (0, 0, 3))
        self.res_net3 = Residual(PARAM_KERNEL_SIZE, PARAM_KERNEL_SIZE,
                                 (3, 3, 1), (1, 1, 0))
        self.res_net4 = Residual(
            PARAM_KERNEL_SIZE,
            PARAM_KERNEL_SIZE, (3, 3, 1), (1, 1, 0),
            end_block=True)
        kernel_3d = math.ceil((band - 6) / 2)
        self.conv2 = nn.Conv3d(
            in_channels=PARAM_KERNEL_SIZE,
            out_channels=128,
            padding=(0, 0, 0),
            kernel_size=(1, 1, kernel_3d),
            stride=(1, 1, 1))
        self.batch_norm2 = nn.Sequential(
            nn.BatchNorm3d(128, eps=0.001, momentum=0.1, affine=True),
            nn.ReLU(inplace=True))
        self.conv3 = nn.Conv3d(
            in_channels=1,
            out_channels=PARAM_KERNEL_SIZE,
            padding=(0, 0, 0),
            kernel_size=(3, 3, 128),
            stride=(1, 1, 1))
        self.batch_norm3 = nn.Sequential(
            nn.BatchNorm3d(
                PARAM_KERNEL_SIZE, eps=0.001, momentum=0.1, affine=True),
            nn.ReLU(inplace=True))
        self.avg_pooling = nn.AvgPool3d(kernel_size=(5, 5, 1))
        self.full_connection = nn.Sequential(
            nn.Linear(PARAM_KERNEL_SIZE, classes)
        )

    def extract_features(self, X):
        x_1x1 = self.conv1x1(X)
        x_1x1 = self.batch_norm1x1(x_1x1).unsqueeze(dim=1)
        x_3x3 = self.conv3x3(X)
        x_3x3 = self.batch_norm3x3(x_3x3).unsqueeze(dim=1)
        x1 = torch.cat([x_3x3, x_1x1], dim=1)
        U = torch.sum(x1, dim=1)
        S = self.pool(U)
        Z = self.conv_se(S)
        attention_vector = torch.cat(
            [
                self.conv_ex(Z).unsqueeze(dim=1),
                self.conv_ex(Z).unsqueeze(dim=1)
            ],
            dim=1)
        attention_vector = self.softmax(attention_vector)
        V = (x1 * attention_vector).sum(dim=1)
        x2 = self.res_net1(V)
        x2 = self.res_net2(x2)
        x2 = self.batch_norm2(self.conv2(x2))
        x2 = x2.permute(0, 4, 2, 3, 1)
        x2 = self.batch_norm3(self.conv3(x2))
        x3 = self.res_net3(x2)
        x3 = self.res_net4(x3)
        x4 = self.avg_pooling(x3)
        x4 = x4.view(x4.size(0), -1)
        return x4

    def forward(self, X):
        features = self.extract_features(X)
        return self.full_connection(features)


model = S3KAIResNet(BAND, CLASSES_NUM, 2).to(device)
summary(model, input_size=(1, img_rows, img_cols, BAND))

def train(net, train_iter, valida_iter, loss, optimizer, device,
          epochs, early_stopping=True, early_num=20):
    loss_list = [100]
    early_epoch = 0
    net = net.to(device)
    print("training on ", device)
    start = time.time()
    for epoch in range(epochs):
        train_acc_sum, n = 0.0, 0
        time_epoch = time.time()
        lr_adjust = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 15, eta_min=0.0, last_epoch=-1)
        for X, y in train_iter:
            batch_count, train_l_sum = 0, 0
            X = X.to(device)
            y = y.to(device)
            y_hat = net(X)
            l = loss(y_hat, y.long())
            optimizer.zero_grad()
            l.backward()
            optimizer.step()
            train_l_sum += l.cpu().item()
            train_acc_sum += (y_hat.argmax(dim=1) == y).sum().cpu().item()
            n += y.shape[0]
            batch_count += 1
        lr_adjust.step()
        valida_acc, valida_loss = record.evaluate_accuracy(
            valida_iter, net, loss, device)
        loss_list.append(valida_loss)
        print('epoch %d, train loss %.6f, train acc %.3f, valida loss %.6f, valida acc %.3f, time %.1f sec'
              % (epoch + 1, train_l_sum / batch_count, train_acc_sum / n,
                 valida_loss, valida_acc, time.time() - time_epoch))
        PATH = "./models1/net_DBA.pt"
        if early_stopping and loss_list[-2] < loss_list[-1]:
            if early_epoch == 0:
                torch.save(net.state_dict(), PATH)
            early_epoch += 1
            loss_list[-1] = loss_list[-2]
            if early_epoch == early_num:
                net.load_state_dict(torch.load(PATH))
                break
        else:
            early_epoch = 0
    print('epoch %d, loss %.4f, train acc %.3f, time %.1f sec'
          % (epoch + 1, train_l_sum / batch_count, train_acc_sum / n,
             time.time() - start))

#  ========== MODIFICATION: Add function to train GMDT classifier ==========
def extract_features_for_dataset(net, data_loader, device):
    """Extract features for all samples in a data loader."""
    net.eval()
    all_features = []
    all_labels = []
    with torch.no_grad():
        for X, y in data_loader:
            X = X.to(device)
            features = net.extract_features(X)
            all_features.append(features.cpu().numpy())
            all_labels.append(y.numpy())
    all_features = np.concatenate(all_features, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    return all_features, all_labels

def train_gmdt_with_tuning(train_features, train_labels, val_features, val_labels,
                           alpha_list, min_samples_split_list):
    """
    Train GMDT classifier with 2D grid search over alpha and min_samples_split.
    Args:
        train_features: Extracted features for training set
        train_labels: Labels for training set
        val_features: Extracted features for validation set
        val_labels: Labels for validation set
        alpha_list: List of alpha values to try (pruning parameter)
        min_samples_split_list: List of min_samples_split values to try
    Returns:
        tuple: (best_model, best_params, best_val_acc, search_results)
    """
    best_val_acc = 0.0
    best_params = None
    best_model = None
    search_results = []
    print("\n" + "=" * 60)
    print("GMDT Hyperparameter Grid Search")
    print(f"Alpha values: {alpha_list}")
    print(f"min_samples_split values: {min_samples_split_list}")
    print(f"Total combinations: {len(alpha_list) * len(min_samples_split_list)}")
    print("=" * 60)
    for alpha in alpha_list:
        for min_samples_split in min_samples_split_list:
            # Train GMDT with current hyperparameters
            gmdt_model = GMDT(
                alpha=alpha, min_samples_split=min_samples_split)
            gmdt_model.fit(train_features, train_labels)
            # Evaluate on validation set
            val_pred = gmdt_model.predict(val_features)
            val_acc = metrics.accuracy_score(val_labels, val_pred)
            search_results.append({
                'alpha': alpha,
                'min_samples_split': min_samples_split,
                'val_accuracy': val_acc})
            print(f"  alpha={alpha:.6f}, min_samples_split={min_samples_split}: "
                  f"Validation Accuracy = {val_acc:.4f}")
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_params = {'alpha': alpha, 'min_samples_split': min_samples_split}
                best_model = gmdt_model
    print(f"\nBest parameters: alpha={best_params['alpha']:.6f}, "
          f"min_samples_split={best_params['min_samples_split']} "
          f"(Val Acc: {best_val_acc:.4f})")
    return best_model, best_params, best_val_acc, search_results
# ========== END MODIFICATION ==========

# # Training

# Generate alpha values for GMDT
alpha_list = [0.01, 0.025, 0.05, 0.1, 0.15]

for index_iter in range(ITER):
    print('iter:', index_iter)
    set_all_seeds(seeds[index_iter])
    net = S3KAIResNet(BAND, CLASSES_NUM, 2)

    if PARAM_OPTIM == 'diffgrad':
        optimizer = optim2.DiffGrad(
            net.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    if PARAM_OPTIM == 'adam':
        optimizer = optim.Adam(
            net.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    time_1 = int(time.time())
    train_indices, test_indices = Utils.sampling(VALIDATION_SPLIT, gt)
    _, total_indices = Utils.sampling(1, gt)

    TRAIN_SIZE = len(train_indices)
    print('Train size: ', TRAIN_SIZE)
    TEST_SIZE = TOTAL_SIZE - TRAIN_SIZE
    print('Test size: ', TEST_SIZE)
    VAL_SIZE = int(TRAIN_SIZE)
    print('Validation size: ', VAL_SIZE)

    print('-----Selecting Small Pieces from the Original Cube Data-----')
    train_iter, valida_iter, test_iter, all_iter = geniter.generate_iter(
        TRAIN_SIZE, train_indices, TEST_SIZE, test_indices, TOTAL_SIZE,
        total_indices, VAL_SIZE, whole_data, PATCH_LENGTH, padded_data,
        INPUT_DIMENSION, 16, gt)

    y_train_dist = gt[train_indices] - 1
    y_test_dist = gt[test_indices] - 1
    y_val_dist = y_test_dist[-VAL_SIZE:]
    y_test_dist = y_test_dist[:-VAL_SIZE]

    dist_save_path = f'./report1/class_distribution_iter{index_iter}.pdf'
    Utils.plot_class_distribution(
        y_train_dist, y_val_dist, y_test_dist, CLASSES_NUM, dist_save_path)

    tic1 = time.time()
    train(net, train_iter, valida_iter, loss, optimizer, device, epochs=PARAM_EPOCH)
    toc1 = time.time()

    pred_test = []
    tic2 = time.time()
    with torch.no_grad():
        for X, y in test_iter:
            X = X.to(device)
            net.eval()
            y_hat = net(X)
            pred_test.extend(np.array(net(X).cpu().argmax(axis=1)))
    toc2 = time.time()
    collections.Counter(pred_test)
    gt_test = gt[test_indices] - 1

    overall_acc = metrics.accuracy_score(gt_test[:-VAL_SIZE], pred_test)
    confusion_matrix = metrics.confusion_matrix(gt_test[:-VAL_SIZE], pred_test)
    each_acc, average_acc = record.aa_and_each_accuracy(confusion_matrix)
    kappa = metrics.cohen_kappa_score(gt_test[:-VAL_SIZE], pred_test)
    Utils.plot_confusion_matrix_heatmap(
        confusion_matrix, save_path=f'./report1/CM_heatmap{index_iter}_A2S2KResNet.pdf',
        title=f'A2S2KResNet Confusion Matrix - OA: {overall_acc:.4f}, Kappa: {kappa:.4f}')
    torch.save(
        net.state_dict(), "./models1/S3KAIResNetpatch_" + str(img_rows) + '_' +
        Dataset + '_split' + str(VALIDATION_SPLIT) + '_lr' + str(lr) +
        PARAM_OPTIM + '_kernel' + str(PARAM_KERNEL_SIZE) + '_iter' + str(index_iter) + '.pt')
    Utils.generate_map_pdf(
        index_iter, all_iter, net, gt_hsi, Dataset, device, total_indices,
        './classification_maps1/' + 'S3KAIResNetpatch_' + str(img_rows) + '_' +
        Dataset + 'split' + str(VALIDATION_SPLIT) + 'lr' + str(lr) + PARAM_OPTIM +
        '_kernel_' + str(PARAM_KERNEL_SIZE))
    KAPPA.append(kappa)
    OA.append(overall_acc)
    AA.append(average_acc)
    TRAINING_TIME.append(toc1 - tic1)
    TESTING_TIME.append(toc2 - tic2)
    ELEMENT_ACC[index_iter, :] = each_acc

    # ========== MODIFICATION: Extract features and train GMDT classifier ==========
    print("\n" + "=" * 60)
    print(f"Extracting Features and training GMDT Classifier - Iteration {index_iter}")
    print("=" * 60)

    # Train GMDT with 2D grid search
    tic3 = time.time()
    train_features, train_labels = extract_features_for_dataset(net, train_iter, device)
    val_features, val_labels = extract_features_for_dataset(net, valida_iter, device)
    gmdt_model, best_params, best_val_acc, search_results = train_gmdt_with_tuning(
        train_features, train_labels, val_features, val_labels,
        alpha_list, PARAM_MIN_SAMPLES_SPLIT_LIST)
    toc3 = time.time()
    
    # Evaluate on test set
    tic4 = time.time()
    test_features, test_labels = extract_features_for_dataset(net, test_iter, device)
    test_pred = gmdt_model.predict(test_features)
    toc4 = time.time()

    train_labels = train_labels.astype(np.int64)
    val_labels = val_labels.astype(np.int64)
    test_labels = test_labels.astype(np.int64)

    overall_acc = metrics.accuracy_score(test_labels, test_pred)
    confusion_matrix = metrics.confusion_matrix(test_labels, test_pred)
    each_acc, average_acc = record.aa_and_each_accuracy(confusion_matrix)
    kappa = metrics.cohen_kappa_score(test_labels, test_pred)

    print(f"Training features shape: {train_features.shape}")
    print(f"Validation features shape: {val_features.shape}")
    print(f"Test features shape: {test_features.shape}")
    print(f"\nGMDT Hyperparameter Search Space:")
    print(f"  Alpha values: {alpha_list}")
    print(f"  min_samples_split values: {PARAM_MIN_SAMPLES_SPLIT_LIST}")
    print(f"  Total combinations: {len(alpha_list) * len(PARAM_MIN_SAMPLES_SPLIT_LIST)}")

    print("\n" + "-" * 40)
    print("GMDT Classifier Test Results:")
    print(f"  Best alpha: {best_params['alpha']:.6f}")
    print(f"  Best min_samples_split: {best_params['min_samples_split']}")
    print(f"  Best validation accuracy: {best_val_acc:.4f}")
    print(f"  Overall Accuracy (OA): {overall_acc:.4f}")
    print(f"  Average Accuracy (AA): {average_acc:.4f}")
    print(f"  Kappa Coefficient: {kappa:.4f}")
    print("-" * 40)
    
    Utils.plot_confusion_matrix_heatmap(
        confusion_matrix, save_path=f'./report1/CM_heatmap{index_iter}_GMDT.pdf',
        title=f'A2S2KResNet+GMDT Confusion Matrix - OA: {overall_acc:.4f}, Kappa: {kappa:.4f}')
    
    # Save GMDT model
    import joblib
    gmdt_model_path = f"./models1/GMDT_iter{index_iter}_model.pkl"
    joblib.dump(gmdt_model, gmdt_model_path)
    print(f"GMDT model saved to: {gmdt_model_path}")
    
    # Generate classification map using GMDT predictions
    all_features = extract_features_for_dataset(net, all_iter, device)[0]
    Utils.generate_map_pdf_GMDT(
        index_iter, gmdt_model, gt_hsi, Dataset, total_indices, all_features,
        './classification_maps1/' + 'S3KAIResNetpatch_' + str(img_rows) + '_' +
        Dataset + 'split' + str(VALIDATION_SPLIT) + 'lr' + str(lr) + PARAM_OPTIM +
        '_kernel_' + str(PARAM_KERNEL_SIZE))
    
    # Store GMDT results
    GMDT_OA.append(overall_acc)
    GMDT_AA.append(average_acc)
    GMDT_KAPPA.append(kappa)
    GMDT_TRAINING_TIME.append(toc3 - tic3)
    GMDT_TESTING_TIME.append(toc4 - tic4)
    GMDT_ELEMENT_ACC[index_iter, :] = each_acc
    GMDT_BEST_PARAMS.append(best_params)
    # ========== END MODIFICATION ==========

# # Map, Records
print("-------- Training Finished -----------")
record.record_output(
    OA, AA, KAPPA, ELEMENT_ACC, TRAINING_TIME, TESTING_TIME,
    './report1/' + 'S3KAIResNetpatch_' + str(img_rows) + '_' + Dataset + 'split'
    + str(VALIDATION_SPLIT) + 'lr' + str(lr) + PARAM_OPTIM + '_kernel_' +
    str(PARAM_KERNEL_SIZE) + '.txt')

# ========== MODIFICATION: Record GMDT results ==========
record.record_gmdt_output(
    GMDT_OA, GMDT_AA, GMDT_KAPPA, GMDT_ELEMENT_ACC, 
    GMDT_TRAINING_TIME, GMDT_TESTING_TIME,
    GMDT_BEST_PARAMS, './report1/' + 'S3KAIResNetpatch_' + str(img_rows) + '_' + 
    Dataset + 'split' + str(VALIDATION_SPLIT) + 'lr' + str(lr) + PARAM_OPTIM + 
    '_kernel_' + str(PARAM_KERNEL_SIZE) + '_GMDT.txt')
# ========== END MODIFICATION ==========