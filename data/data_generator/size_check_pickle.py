import pickle
import numpy as np

with open("DF_AMORTIZED_ER_5.pickle", "rb") as f:
    x_tr, x_va, x_te, A_tr, A_va, A_te = pickle.load(f)

print('x_tr', x_tr.shape)
print('A_tr', A_tr.shape)
print('x_va', x_va.shape)
print('A_va', A_va.shape)
print('x_te', x_te.shape)
print('A_te', A_te.shape)

print('np.sum(np.abs(A_tr[0]-A_tr[1] =', np.sum(np.abs(A_tr[0]-A_tr[1])))
print('np.sum(np.abs(A_tr[1]-A_tr[2] =', np.sum(np.abs(A_tr[1]-A_tr[2])))

#from sklearn.metrics import roc_auc_score

#true = batch_relations.cpu().numpy().flatten()
#pred = prob[:,:, :,1].detach().cpu().numpy().flatten()

#auc = roc_auc_score(true, pred)
