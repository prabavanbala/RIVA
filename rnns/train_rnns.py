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


def train_epoch(model, optimizer, device, train_loader, args, epoch):
    model.train()
    epoch_loss = 0

    for batch_idx, (batch_feats, batch_targets) in enumerate(train_loader):
        batch_feats, batch_targets = batch_feats.to(device), batch_targets.to(device)

        optimizer.zero_grad()
        # forward
        output = model(batch_feats)
        loss = nn.MSELoss()(output, batch_targets)
        # backward and update optimizer
        loss.backward()
        optimizer.step()

        # print training information every 25 mini-batches
        if (batch_idx + 1) % 5 == 0:
            print('\rTrain Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.4f}'.format(
                epoch, batch_idx * len(batch_feats), len(train_loader.dataset),
                       100. * batch_idx / len(train_loader), loss.item()), end='')
        sys.stdout.flush()

        epoch_loss += loss.item()
    epoch_loss /= len(train_loader)
    print('\r')
    return optimizer, epoch_loss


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
    return epoch_test_loss

if __name__ == '__main__':
    # torch versions
    print('torch version: ' + torch.__version__)
    print('cuda  version: ' + torch.version.cuda)
    print('cudnn version: ' + str(torch.backends.cudnn.version()))
    # choose cuda device
    print('device count:'+ str(torch.cuda.device_count()))
    torch.cuda.set_device(7)
    print(f'current device id: {torch.cuda.current_device()}')
    print('current device name  : ' + torch.cuda.get_device_name())
    # cuda is available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'device : {device}')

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
        train_loader = DataLoader(
            SimDataset1D(dataset=args.dataset, flag='train', field=args.field, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        val_loader = DataLoader(
            SimDataset1D(dataset=args.dataset, flag='valid', field=args.field, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        test_loader = DataLoader(
            SimDataset1D(dataset=args.dataset, flag='test', field=args.field, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
    else:  # 2D-datasets
        train_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='train', field=args.field, dim=args.dim,
                         lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        val_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='valid', field=args.field, dim=args.dim,
                         lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        test_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='test', field=args.field, dim=args.dim,
                         lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))

    # set save paths
    now = datetime.now()
    timestamp = now.isoformat().split('T')[0]
    save_folder = '{}{}-{}-{}{}-exp{}(pred{})/'.format(args.result_path, cfg, args.dataset, args.field,
                                               args.dim, timestamp,args.pred_steps)  # './results/config_demo-exp2023-11-11/'
    if not os.path.exists(save_folder):
        os.mkdir(save_folder)
    print(f'results save folder: {save_folder}')

    # define model & optimizer

    model = JointTransformer(args.num_nodes, args.hid_dim, args.num_heads, args.enc_num_layers,
                             pred_steps=args.pred_steps)
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.init_lr, weight_decay=args.weight_decay)
    # optimizer = optim.Adam(model.parameters())
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
    #                                                  factor=args.lr_reduce_factor,
    #                                                  patience=args.lr_schedule_patience,
    #                                                  verbose=True)

    # train process
    # At any point you can hit Ctrl + C to break out of training early.
    writer = SummaryWriter(log_dir=save_folder + 'log/')  # './results/config_demo-exp2023-11-11/log/'
    epoch_train_losses, epoch_val_losses = [], []
    per_epoch_time = []
    best_train_loss = 9.9e7
    best_train_epoch = 0
    best_val_loss = 9.9e7
    best_val_epoch = 0
    start0 = time.time()

    for epoch in range(args.num_epochs):

        start = time.time()  # used for record time for each epoch.

        optimizer, epoch_train_loss = train_epoch(model, optimizer, device, train_loader, args, epoch)
        epoch_val_loss = evaluate_network(model, device, val_loader, args, epoch)

        epoch_train_losses.append(epoch_train_loss)
        epoch_val_losses.append(epoch_val_loss)

        per_epoch_time.append(time.time() - start)

        # ========================================================================= #
        # Saving checkpoint
        ckpt_dir = os.path.join(save_folder, "RUN_")
        if not os.path.exists(ckpt_dir):
            os.makedirs(ckpt_dir)
        ckpt_path = '{}.pkl'.format(ckpt_dir + "/epoch_" + str(epoch))
        torch.save(model.state_dict(), ckpt_path)
        files = glob.glob(ckpt_dir + '/*.pkl')
        for file in files:
            if file.split('_')[-1][0] == 'l':
                continue
            epoch_nb = file.split('_')[-1]
            epoch_nb = int(epoch_nb.split('.')[0])
            if epoch_nb < epoch - 1:
                os.remove(file)
        # record the best loss and epoch number
        if best_val_loss > epoch_val_loss:
            if os.path.exists(f'{ckpt_dir}/best_val_epoch{best_val_epoch}_loss{round(best_val_loss, 4)}.pkl'):
                os.remove(f'{ckpt_dir}/best_val_epoch{best_val_epoch}_loss{round(best_val_loss, 4)}.pkl')
            best_val_loss = epoch_val_loss
            best_val_epoch = epoch
            best_val_ckpt_path = f'{ckpt_dir}/best_val_epoch{best_val_epoch}_loss{round(best_val_loss, 4)}.pkl'
            torch.save(model.state_dict(), best_val_ckpt_path)
        if best_train_loss > epoch_train_loss:
            if os.path.exists(
                    f'{ckpt_dir}/best_train_epoch{best_train_epoch}_loss{round(best_train_loss, 4)}.pkl'):
                os.remove(f'{ckpt_dir}/best_train_epoch{best_train_epoch}_loss{round(best_train_loss, 4)}.pkl')
            best_train_loss = epoch_train_loss
            best_train_epoch = epoch
            best_train_ckpt_path = f'{ckpt_dir}/best_train_epoch{best_train_epoch}_loss{round(best_train_loss, 4)}.pkl'
            torch.save(model.state_dict(), best_train_ckpt_path)

    # ======================================================================================= #
    test_loss= evaluate_network(model, device, test_loader, args, epoch=0)
    # epoch_val_loss = evaluate_network(model, device, val_loader, args, epoch)
    print("Test Loss: {:.4f}".format(test_loss))
    print("TOTAL TIME TAKEN: {:.4f}s".format(time.time() - start0))
    # ======================================================================================= #



