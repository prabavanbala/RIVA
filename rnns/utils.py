import sys

import networkx as nx
import scipy
import torch
import numpy as np



def normalized_laplacian(adj_matrix):
    adj_matrix[adj_matrix > 0.5] = 1.0
    adj_matrix[adj_matrix <= 0.5] = 0.0

    R = np.sum(adj_matrix, axis=1)
    # R_sqrt = 1 / np.sqrt(R)  # may be a problem.
    R_sqrt = [0 if i == 0 else 1 / np.sqrt(i) for i in R]
    if any(np.isinf(R_sqrt)):
        R_sqrt[np.isinf(R_sqrt)] = 0.
    if any(np.isnan(R_sqrt)):
        R_sqrt[np.isnan(R_sqrt)] = 0.
    D_sqrt = np.diag(R_sqrt)

    I = np.eye(adj_matrix.shape[0])
    return I - np.matmul(np.matmul(D_sqrt, adj_matrix), D_sqrt)


def get_laplacian_PE(g):
    # build symmetric adjacency matrix
    # sym_g = g + g.T.multiply(g.T > g) - g.multiply(g.T > g)
    sym_g = g + np.multiply(g.T, (g.T > g)) - np.multiply(g, (g.T > g))  # no problem
    lap_mat = normalized_laplacian(sym_g)

    eig_vlaue, eig_vector = np.linalg.eig(lap_mat)
    eig_vector = np.real(eig_vector)
    eig_vector[eig_vector < 1e-10] = 0.0
    # eig_vlaue, eig_vector = scipy.linalg.eig(lap_mat)
    # (eig_vlaue, eig_vector) = torch.linalg.eig(lap_mat)
    # if all(np.isreal(eig_vlaue)):
    #     pass
    # else:
    #     np.save('notreal.npy',g)
    #     sys.exit('encountered a matrix which is not all real.')
    return eig_vector


def set_seeds(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


if __name__ == '__main__':
    import time

    net = nx.erdos_renyi_graph(5, p=0.4, directed=True)
    g = np.array(nx.adjacency_matrix(net).todense())
    t1 = time.time()
    output = get_laplacian_PE(g)
    t11 = time.time()
    print('get_laplacian_PE time consumption: {(t11 - t1) * 1000}ms')
    print(output.shape)
