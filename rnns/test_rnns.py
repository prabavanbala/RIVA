import argparse
import glob
import os
import sys
import time
from datetime import datetime
import numpy as np
import torch
from tensorboardX import SummaryWriter
from torch import optim
from torch.utils.data import DataLoader
# from tqdm import tqdm
import torch.nn as nn
import requests

from dataloader_rnn import SimDataset1D
from dataloader_rnn import SimDataset2D
from multi_variables_rnns import JointLSTM
from multi_variables_rnns import JointTransformer

from args import arg_parse
from utils import set_seeds


# ######### #
# params = {
#     'font.family': 'Times New Roman',
#     'figure.figsize': (5.0, 5.0),
#     'axes.labelsize': 'x-large',
#     'axes.titlesize': 'xx-large',
#     'xtick.labelsize': 'large',
#     'ytick.labelsize': 'large',
#     'legend.loc': 'best',
#     'legend.fontsize': 'large'
# }
# mpl.rcParams.update(params)


# ######### #


def evaluate_network(model, device, test_loader, args, epoch):
    model.eval()
    epoch_test_loss = 0

    with (torch.no_grad()):
        for batch_idx, (batch_feats, batch_targets) in enumerate(test_loader):
            batch_feats, batch_targets = batch_feats.to(device), batch_targets.to(device)
            output = model(batch_feats)
            loss = nn.MSELoss()(output, batch_targets)
            epoch_test_loss += loss.detach().item()
        epoch_test_loss /= len(test_loader)

    print('\rTest set: Average loss: {:.4f}\t'.format(epoch_test_loss))
    return output, batch_targets, epoch_test_loss


if __name__ == '__main__':
    # torch versions
    print('torch version: ' + torch.__version__)
    print('cuda  version: ' + torch.version.cuda)
    print('cudnn version: ' + str(torch.backends.cudnn.version()))
    # set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'device : {device}')

    # choose cuda device
    # device_id = 0
    # if torch.cuda.is_available():
    #     print('device count:'+ str(torch.cuda.device_count()))
    #     torch.cuda.set_device(device_id)
    #     print(f'current device id: {torch.cuda.current_device()}')
    #     print('current device name  : ' + torch.cuda.get_device_name())

    # ================================================================= #
    torch.set_default_tensor_type('torch.cuda.FloatTensor')

    # get parameters from args
    cfg = 'cfg_default_rnn'
    args = arg_parse(config_name=cfg, prefix='../configs/')

    # set seeds
    set_seeds(args.seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = True
    torch.cuda.empty_cache()

    # load data
    if args.dataset.split("_")[0] in ['kuramoto5', 'kuramoto10']:  # 1D-datasets
        test_loader = DataLoader(
            SimDataset1D(dataset=args.dataset, flag='test', field=args.field, lable_length=args.pred_steps),
            batch_size=SimDataset1D(dataset=args.dataset, flag='test', field=args.field,
                                    lable_length=args.pred_steps).__len__(), shuffle=False,
            generator=torch.Generator(device=device))
    else:  # 2D-datasets
        test_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='test', field=args.field, dim=args.dim,
                         lable_length=args.pred_steps),
            batch_size=SimDataset2D(dataset=args.dataset, flag='test').__len__(), shuffle=False,
            generator=torch.Generator(device=device))

    ckpt_content_path = 'cfg_default_rnn-springs10_rain-locx-exp2024-05-08(pred10)/RUN_/best_val_epoch963_loss0.0591.pkl'

    pred_path = '../results_rnns/predictions/' + ckpt_content_path.split('/')[-3]
    ckpt_path = '../results_rnns/' + ckpt_content_path

    model = JointTransformer(args.num_nodes, args.hid_dim, args.num_heads, args.enc_num_layers,
                             pred_steps=args.pred_steps)
    model.load_state_dict(torch.load(ckpt_path))
    model.to(device)

    model = nn.DataParallel(model, device_ids=[0, 1, 2, 3])

    start = time.time()  # used for record time for each epoch.
    # pred_output, pred_adj, test_loss, test_acc = evaluate_network(model, device, test_loader, 0)
    pred_output, truth_output, test_loss = evaluate_network(model, device, test_loader, args, 0)

    p_tot = 0
    corr_matrix = np.corrcoef(pred_output.view(1, -1).detach().cpu().numpy(),
                              truth_output.view(1, -1).detach().cpu().numpy())
    p_tot = corr_matrix[0, 1]

    pred_output = pred_output.view(-1, pred_output.shape[-1]).detach().cpu().numpy()
    truth_output = truth_output.view(-1, truth_output.shape[-1]).detach().cpu().numpy()
    p_sam = []

    for i in range(pred_output.shape[0]):
        corr_matrix = np.corrcoef(pred_output[i, :], truth_output[i, :])
        pearson_corr = corr_matrix[0, 1]
        p_sam.append(pearson_corr)

    print('=' * 80)
    print("TOTAL TIME TAKEN: {:.4f}s".format(time.time() - start))
    print("Test Loss(MSE): {:.4f}".format(test_loss))
    print('Test Sample_Pearson:{:.4f}'.format(np.mean(p_sam)))
    print('Test Total_Pearson:{:.4f}'.format(p_tot))
    print('=' * 80)
