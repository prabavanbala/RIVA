import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

'''
used for kuramoto-1D and other 1d dimension datsets.
'''


class SimDataset1D(Dataset):
    def __init__(self, dataset='kuramoto', flag='train', field='sinphi', input_length=100, lable_length=10):
        assert flag in ['train', 'valid', 'test']
        self.flag = flag
        self.dataset = dataset
        self.field = field
        self.input_length = input_length
        self.label_length = lable_length
        self.x, self.y = self.__load_data__(self.dataset, self.flag, self.field,
                                            self.input_length, self.label_length)
        self.x, self.y = self.preprocess(self.x, self.y, self.flag)
    def __getitem__(self, index):
        return self.x[index], self.y[index]
    def __len__(self):
        return len(self.x)
    # =========================================================#
    @staticmethod
    def __load_data__(dataset, flag, field='sinphi', input_length=100, label_length=10):
        data = np.load(f'../data/{dataset}/{field}_{flag}.npy')
        data_x = np.array(data[:, :, :input_length], dtype=np.float32)
        data_y = np.array(data[:, :, input_length:input_length + label_length], dtype=np.float32)

        # get a part of whole dataset
        train_length = 10000
        test_length = 2000
        if flag == 'train':
            data_x, data_y = data_x[:train_length, ...], data_y[:train_length, ...]
        else:
            data_x, data_y = data_x[:test_length, ...], data_y[:test_length, ...]
        return data_x, data_y

    @staticmethod
    def preprocess(x, y, flag):
        assert flag in ['train', 'valid', 'test']
        x = x.transpose(0, 2, 1)
        y = y.transpose(0, 2, 1)
        return x, y


class SimDataset2D(Dataset):
    def __init__(self, dataset='springs', flag='train', field='loc', dim='x', input_length=100, lable_length=10):
        assert flag in ['train', 'valid', 'test']
        self.flag = flag
        self.dataset = dataset
        self.field = field
        self.dim = dim
        self.input_length = input_length
        self.label_length = lable_length

        self.x, self.y = self.__load_data__(self.dataset, self.flag, self.field, self.dim, self.input_length,
                                            self.label_length)

        self.x, self.y = self.preprocess(self.x, self.y, self.flag)

    def __getitem__(self, index):
        return self.x[index], self.y[index]

    def __len__(self):
        # 返回数据的长度
        return len(self.x)

    # =========================================================#
    @staticmethod
    def __load_data__(dataset, flag, field='loc', dim='x', input_length=100, label_length=10):

        if field == 'vel':
            data = np.load(f'../data/{dataset}/vel_{flag}.npy')
        elif field == 'loc':
            data = np.load(f'../data/{dataset}/vel_{flag}.npy')
        else:
            print('DATA FIELD ERROR! NO SUCH FIELD!')
            sys.exit()

        if dim == 'x':
            idx_dim = 0
        elif dim == 'y':
            idx_dim = 1
        else:
            print('DATA DIM ERROR! EXCEED DIMENSION!')
            sys.exit()

        # Normalize to [-1, 1]
        # data_max = data.max()
        # data_min = data.min()
        # data = (data - data_min) * 2 / (data_max - data_min) - 1

        data_x = np.array(data[:, :input_length, idx_dim, :], dtype=np.float32)
        data_y = np.array(data[:, input_length:input_length + label_length, idx_dim, :], dtype=np.float32)

        # get a part of whole dataset
        train_length = 10000
        test_length = 2000
        if flag == 'train':
            data_x, data_y = data_x[:train_length, ...], data_y[:train_length, ...]
        else:
            data_x, data_y = data_x[:test_length, ...], data_y[:test_length, ...]
        return data_x, data_y

    @staticmethod
    def preprocess(x, y, flag):
        assert flag in ['train', 'valid', 'test']
        # x = x.transpose(0, 2, 1)
        # y = y.transpose(0, 2, 1)

        return x, y

if __name__ == '__main__':
    data = SimDataset1D()