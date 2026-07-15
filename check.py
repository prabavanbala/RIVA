import numpy as np
x = np.load('./data/diffusion10_ER_/x_train.npy')  # (num_sims, n_nodes, T)
# pick one trajectory, look at pairwise correlation across nodes over the tail window
sample = x[0]              # (n_nodes, T)
tail = sample[:, 80:]      # the window your model actually sees
print(np.corrcoef(tail))   # if entries are ~all +1 or -1, nodes are moving in lockstep -> single-mode collapse