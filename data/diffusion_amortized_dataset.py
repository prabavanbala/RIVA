import numpy as np
import torch
from torch.utils.data import Dataset
import pickle


class DiffusionAmortizedDataset(Dataset):
    def __init__(self, path, flag='train', input_length=50, label_length=10):
        with open(path, 'rb') as f:
            #x_tr, x_va, x_te, A = pickle.load(f)
            x_tr, x_va, x_te, A_tr, A_va, A_te = pickle.load(f)

        if flag == "train":
            data = x_tr
            graphs = A_tr
        
        elif flag == "valid":
            data = x_va
            graphs = A_va
        
        else:
            data = x_te
            graphs = A_te

        #self.A = A.astype(np.float32)
        graphs = graphs.astype(np.float32)

        #print("Data shape:", data.shape)
        #print("Graphs shape:", graphs.shape)
        #print("Number of trajectories:", len(data))
        #print("Number of graphs:", len(graphs))

        self.x, self.y, self.graphs = self._build_windows(
            data,
            graphs,
            input_length,
            label_length
        )
        print("x:", self.x.shape)
        print("y:", self.y.shape)
        print("graphs:", self.graphs.shape)

    '''def _build_windows(self, data, graphs, input_length, label_length):

        X = []
        Y = []
        G = []
    
        T = data.shape[1]
    
        for traj, graph in zip(data, graphs):
    
            for t in range(T - input_length - label_length):
    
                X.append(traj[t:t+input_length])
                Y.append(traj[t+input_length:t+input_length+label_length])
                G.append(graph)
    
        return (
            np.asarray(X, dtype=np.float32),
            np.asarray(Y, dtype=np.float32),
            np.asarray(G, dtype=np.float32),
        )'''
    
    def _build_windows(self, data, graphs, input_length, label_length):

        X, Y, G = [], [], []
    
        T = data.shape[1] #if only one sequence per graph wanted comment this out 1
    
        for idx, traj in enumerate(data):
    
            for t in range(T-input_length-label_length):
    
                x = traj[t:t+input_length]
                y = traj[t+input_length:t+input_length+label_length]
                #x = traj[:input_length] #2
                #y = traj[input_length:input_length+label_length] #3
    
                X.append(x)
                Y.append(y)
                G.append(graphs[idx])
    
        return (
            np.array(X,dtype=np.float32),
            np.array(Y,dtype=np.float32),
            np.array(G,dtype=np.float32)
        )

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):

        #if idx == 0:
            #print("getitem x shape:", self.x[idx].shape)
        return (
            torch.tensor(self.x[idx]),
            torch.tensor(self.y[idx]),
            torch.tensor(self.graphs[idx])
            #torch.tensor(self.graphs[idx])
        )