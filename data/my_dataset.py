import sys
import numpy as np
from torch.utils.data import Dataset, DataLoader

'''
used for kuramoto5-1D and other 1d dimension datsets.
'''


class SimDataset1D(Dataset):
    def __init__(self, dataset='kuramoto5', flag='train', field='sinphi', input_length=100, lable_length=10):
        assert flag in ['train', 'valid', 'test']
        self.flag = flag
        self.dataset = dataset
        self.field = field
        self.input_length = input_length
        self.label_length = lable_length

        self.x, self.y, self.r = self.__load_data__(self.dataset, self.flag, self.field,
                                                    self.input_length, self.label_length)

        self.x, self.y, self.r = self.preprocess(self.x, self.y, self.r, self.flag)

    def __getitem__(self, index):
        return self.x[index], self.y[index], self.r[index]

    def __len__(self):
        return len(self.x)

    # =========================================================#
    @staticmethod
    def __load_data__(dataset, flag, field='sinphi', input_length=100, label_length=10):
        edges = np.array(np.load(f'./data/{dataset}/edges_{flag}.npy'), dtype=np.float32)
        data = np.load(f'./data/{dataset}/{field}_{flag}.npy')

        # edges = np.array(np.load(f'./{dataset}/edges_{flag}.npy'), dtype=np.float32)
        # data = np.load(f'./{dataset}/{field}_{flag}.npy')

        # normalization
        # data_max = data.max()
        # data_min = data.min()
        # data = (data - data_min) * 2 / (data_max - data_min) - 1

        # data_x = np.array(data[:, :, :-label_length], dtype=np.float32)
        # data_y = np.array(data[:, :, -label_length:], dtype=np.float32)
        data_x = np.array(data[:, :, :input_length], dtype=np.float32)
        data_y = np.array(data[:, :, input_length:input_length + label_length], dtype=np.float32)

        edges = np.squeeze(edges)

        return data_x, data_y, edges

    @staticmethod
    def preprocess(x, y, r, flag):
        assert flag in ['train', 'valid', 'test']
        # more preprocess codes
        # r[r > 0.0] = 1.0

        # define dataset size
        # len_train = 50000
        # len_test = 10000
        # if flag == 'train':
        #     x = x[:len_train, ...]
        #     y = y[:len_train, ...]
        #     r = r[:len_train, ...]
        # else:
        #     x = x[:len_test, ...]
        #     y = y[:len_test, ...]
        #     r = r[:len_test, ...]

        return x, y, r


'''
used for springs5_50-2D and charged5-2D,
here only use one dim of one field. 
'''


class SimDataset2D(Dataset):
    def __init__(self, dataset='springs', flag='train', field='loc', dim='x', input_length=100, lable_length=10):
        assert flag in ['train', 'valid', 'test']
        self.flag = flag
        self.dataset = dataset
        self.field = field
        self.dim = dim
        self.input_length = input_length
        self.label_length = lable_length

        # self.datapath = f'./data/{self.dataset}/{self.dataset}_{flag}.npy'
        self.x, self.y, self.r = self.__load_data__(self.dataset, self.flag, self.field, self.dim, self.input_length,
                                                    self.label_length)

        self.x, self.y, self.r = self.preprocess(self.x, self.y, self.r, self.flag)

    def __getitem__(self, index):
        return self.x[index], self.y[index], self.r[index]

    def __len__(self):
        # 返回数据的长度
        return len(self.x)

    # =========================================================#
    @staticmethod
    def __load_data__(dataset, flag, field='loc', dim='x', input_length=100, label_length=10):
        edges = np.array(np.load(f'./data/{dataset}/edges_{flag}.npy'), dtype=np.float32)

        if field == 'vel':
            # data = np.load(f'./data/{dataset}/vel_{flag}_{dataset}.npy')
            data = np.load(f'./data/{dataset}/vel_{flag}.npy')
        elif field == 'loc':
            # data = np.load(f'./data/{dataset}/loc_{flag}_{dataset}.npy')
            data = np.load(f'./data/{dataset}/vel_{flag}.npy')
        else:
            print('DATA FIELD ERROR! NO SUCH FIELD!')
            sys.exit()
        # if dim > data.shape[2]:
        #     print('DATA DIM ERROR! EXCEED DIMENSION!')
        #     sys.exit()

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

        # split training segments and prediction segments
        # data_x = np.array(data[:, :-label_length, idx_dim, :], dtype=np.float32)
        # data_y = np.array(data[:, -label_length:, idx_dim, :], dtype=np.float32)
        data_x = np.array(data[:, :input_length, idx_dim, :], dtype=np.float32)
        data_y = np.array(data[:, input_length:input_length + label_length, idx_dim, :], dtype=np.float32)

        # get a part of whole dataset
        train_length = 50000
        test_length = 10000
        if flag == 'train':
            data_x, data_y, edges = data_x[:train_length, ...], data_y[:train_length, ...], edges[:train_length, ...]
        else:
            data_x, data_y, edges = data_x[:test_length, ...], data_y[:test_length, ...], edges[:test_length, ...]
        return data_x, data_y, edges

    @staticmethod
    def preprocess(x, y, r, flag):
        assert flag in ['train', 'valid', 'test']
        x = x.transpose(0, 2, 1)
        y = y.transpose(0, 2, 1)
        r = r

        return x, y, r


class SimDataset2D_unaligned(Dataset):
    def __init__(self, dataset='springs', flag='test', field='loc', dim='x', input_length=80, lable_length=20):
        assert flag in ['train', 'valid', 'test']
        self.flag = flag
        self.dataset = dataset
        self.field = field
        self.dim = dim
        self.input_length = input_length
        self.label_length = lable_length

        # self.datapath = f'./data/{self.dataset}/{self.dataset}_{flag}.npy'
        self.x, self.y, self.r = self.__load_data__(self.dataset, self.flag, self.field, self.dim, self.input_length,
                                                    self.label_length)

        self.x, self.y, self.r = self.preprocess(self.x, self.y, self.r, self.flag)

    def __getitem__(self, index):
        return self.x[index], self.y[index], self.r[index]

    def __len__(self):
        # 返回数据的长度
        return len(self.x)

    # =========================================================#
    @staticmethod
    def __load_data__(dataset, flag, field='loc', dim='x', input_length=100, label_length=10):
        edges = np.array(np.load(f'./data/{dataset}/edges_{flag}.npy'), dtype=np.float32)

        if field == 'vel':
            # data = np.load(f'./data/{dataset}/vel_{flag}_{dataset}.npy')
            data = np.load(f'./data/{dataset}/vel_{flag}.npy')
        elif field == 'loc':
            # data = np.load(f'./data/{dataset}/loc_{flag}_{dataset}.npy')
            data = np.load(f'./data/{dataset}/vel_{flag}.npy')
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

        # split training segments and prediction segments
        # data_x = np.array(data[:, :-label_length, idx_dim, :], dtype=np.float32)
        # data_y = np.array(data[:, -label_length:, idx_dim, :], dtype=np.float32)
        data_x = np.array(data[:, :input_length, idx_dim, :], dtype=np.float32)
        data_y = np.array(data[:, input_length:input_length + label_length, idx_dim, :], dtype=np.float32)

        # get a part of whole dataset
        # train_length = 50000
        # test_length = 10000
        # if flag == 'train':
        #     data_x, data_y, edges = data_x[:train_length, ...], data_y[:train_length, ...], edges[:train_length, ...]
        # else:
        #     data_x, data_y, edges = data_x[:test_length, ...], data_y[:test_length, ...], edges[:test_length, ...]
        return data_x, data_y, edges

    @staticmethod
    def preprocess(x, y, r, flag):
        assert flag in ['train', 'valid', 'test']
        x = x.transpose(0, 2, 1)
        y = y.transpose(0, 2, 1)
        r = r

        return x, y, r


if __name__ == '__main__':
    pass
