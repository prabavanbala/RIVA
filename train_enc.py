import argparse
import glob
import os
import time
from datetime import datetime
import numpy as np
import torch
from sklearn.metrics import accuracy_score
from tensorboardX import SummaryWriter
from torch import optim, nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from data.my_dataset import SimDataset2D, SimDataset1D
from modules.Encoder import Encoder
from utils.args import arg_parse
from utils.metrics import nll_gaussian, kl_categorical_uniform, edge_accuracy, edge_tot_pearson
from utils.utils import set_seeds

'''
train function
'''


def train_epoch(model, optimizer, device, train_loader, args, epoch):
    model.train()
    epoch_train_acc = 0
    epoch_loss = 0
    # epoch_kl = 0
    # epoch_nll = 0
    for batch_idx, (batch_feats, batch_targets, batch_relations) in enumerate(train_loader):
        batch_feats, batch_targets, batch_relations = batch_feats.to(device), batch_targets.to(
            device), batch_relations.to(device)

        optimizer.zero_grad()
        # model.forward()
        output, adjs = model(batch_feats)

        # adj loss
        adj_loss = nn.MSELoss()(adjs, batch_relations)
        # epoch_train_acc += edge_accuracy(adjs, batch_relations)
        epoch_train_acc += edge_tot_pearson(adjs, batch_relations)

        # output loss
        if args.pred_steps == output.shape[-1]:
            output_loss = nn.MSELoss()(output, batch_targets)
            loss = output_loss + adj_loss
        else:
            output_loss = torch.tensor(0)
            loss = adj_loss + output_loss

        # backward and update optimizer
        loss.backward()
        optimizer.step()

        epoch_loss += loss.detach().item()

    epoch_loss /= len(train_loader)
    epoch_train_acc /= len(train_loader)

    return optimizer, epoch_loss, epoch_train_acc
    # return optimizer, epoch_loss, epoch_train_acc, epoch_kl, epoch_nll


def evaluate_network(model, device, test_loader, args, epoch):
    model.eval()
    epoch_test_loss = 0
    epoch_test_acc = 0
    # epoch_kl = 0
    # epoch_nll = 0
    with (torch.no_grad()):
        for batch_idx, (batch_feats, batch_targets, batch_relations) in enumerate(test_loader):
            batch_feats, batch_targets, batch_relations = batch_feats.to(device), batch_targets.to(
                device), batch_relations.to(device)

            output, adjs = model(batch_feats)
            # adj loss
            adj_loss = nn.MSELoss()(adjs, batch_relations).detach().item()
            # adj accuracy(edge_accuracy for discrete data and pearson for continuous data)
            # epoch_test_acc += edge_accuracy(adjs, batch_relations)
            epoch_test_acc += edge_tot_pearson(adjs, batch_relations)

            # output loss
            if args.pred_steps == output.shape[-1]:
                output_loss = nn.MSELoss()(output, batch_targets).detach().item()
            else:
                output_loss = 0

            # total loss
            epoch_test_loss += (output_loss + adj_loss)

        epoch_test_loss /= len(test_loader)
        epoch_test_acc /= len(test_loader)

    return epoch_test_loss, epoch_test_acc


if __name__ == '__main__':
    # torch versions
    print('torch version: ' + torch.__version__)
    print('cuda  version: ' + torch.version.cuda)
    print('cudnn version: ' + str(torch.backends.cudnn.version()))
    print('device name  : ' + torch.cuda.get_device_name(0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'device : {device}')

    torch.set_default_tensor_type('torch.cuda.FloatTensor')

    # get parameters from args
    config = argparse.ArgumentParser(description='config path.')
    config.add_argument('--cfg', dest='cfg', type=str, default='cfg_default_enc',
                        help='name of parameter configs.')
    args = arg_parse(config.parse_args().cfg)

    # set seeds
    set_seeds(args.seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = True
    torch.cuda.empty_cache()

    # load data
    if args.dataset.split("_")[0] in ['kuramoto5', 'kuramoto10']:  # 1D-datasets
        train_loader = DataLoader(
            SimDataset1D(dataset=args.dataset, flag='train', field=args.field, input_length=args.input_dim,
                         lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        val_loader = DataLoader(
            SimDataset1D(dataset=args.dataset, flag='valid', field=args.field, input_length=args.input_dim,
                         lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        test_loader = DataLoader(
            SimDataset1D(dataset=args.dataset, flag='test', field=args.field, input_length=args.input_dim,
                         lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
    else:  # 2D-datasets
        train_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='train', field=args.field, dim=args.dim,
                         input_length=args.input_dim, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        val_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='valid', field=args.field, dim=args.dim,
                         input_length=args.input_dim, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        test_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='test', field=args.field, dim=args.dim,
                         input_length=args.input_dim, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))

    # set save paths
    now = datetime.now()
    timestamp = now.isoformat().split('T')[0]
    save_folder = '{}{}-{}-{}{}-exp{}/'.format(args.result_path, config.parse_args().cfg, args.dataset, args.field,
                                               args.dim, timestamp)  # './results/config_demo-exp2023-11-11/'
    if not os.path.exists(save_folder):
        os.mkdir(save_folder)
    print(f'results save folder: {save_folder}')

    # define model & optimizer
    # model = RIFormer(args.num_nodes, args.input_dim, args.hid_dim, args.output_dim, args.pred_steps,
    #          args.num_heads, args.enc_emb_type, args.enc_num_layers, args.tau, args.dec_num_layers,
    #          residual=args.residual,
    #          PE=args.PE, prop=args.prop, predictor_type=args.predictor)
    model = Encoder(args.num_nodes, args.input_dim, args.hid_dim, args.output_dim, args.num_heads,
                    args.enc_emb_type, args.enc_num_layers, args.pred_steps, args.dropout, args.tau,
                    residual=args.residual)
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.init_lr, weight_decay=args.weight_decay)
    # optimizer = optim.Adam(model.parameters())
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
                                                     factor=args.lr_reduce_factor,
                                                     patience=args.lr_schedule_patience,
                                                     verbose=True)

    # train process
    # At any point you can hit Ctrl + C to break out of training early.
    writer = SummaryWriter(log_dir=save_folder + 'log/')  # './results/config_demo-exp2023-11-11/log/'
    epoch_train_losses, epoch_val_losses = [], []
    epoch_train_accs, epoch_val_accs = [], []
    epoch_train_kls, epoch_train_nlls = [], []
    per_epoch_time = []
    best_train_loss = np.inf
    best_train_acc = 0.1
    best_train_epoch = 0
    best_val_loss = np.inf
    best_val_acc = 0.1
    best_val_epoch = 0
    start0 = time.time()
    try:
        with tqdm(range(args.num_epochs)) as t:
            for epoch in t:

                # t.set_description(f'Epoch {epoch + 1}/{args.num_epochs}')
                t.set_description(f'Epochs')

                start = time.time()  # used for record time for each epoch.

                optimizer, epoch_train_loss, epoch_train_acc = train_epoch(model, optimizer,
                                                                           device,
                                                                           train_loader,
                                                                           args,
                                                                           epoch)
                print('\r')
                epoch_val_loss, epoch_val_acc = evaluate_network(model, device, val_loader, args, epoch)

                epoch_train_losses.append(epoch_train_loss)
                epoch_val_losses.append(epoch_val_loss)
                epoch_train_accs.append(epoch_train_acc)
                epoch_val_accs.append(epoch_val_acc)
                # epoch_train_kls.append(epoch_train_kl)
                # epoch_train_nlls.append(epoch_train_nll)

                writer.add_scalar('train/_loss', epoch_train_loss, epoch)
                writer.add_scalar('train/_acc', epoch_train_acc, epoch)
                # writer.add_scalar('train/_kl', epoch_train_kl, epoch)
                # writer.add_scalar('train/_nll', epoch_train_nll, epoch)
                writer.add_scalar('val/_loss', epoch_val_loss, epoch)
                writer.add_scalar('test/_acc', epoch_val_acc, epoch)
                writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch)

                t.set_postfix({'time': '%.2f' % (time.time() - start),
                               'lr': '%.4e' % optimizer.param_groups[0]['lr'],
                               'train_loss': '%.4f' % epoch_train_loss,
                               'train_acc': '%.4f' % epoch_train_acc,
                               # 'train_kl': '%.4f' % epoch_train_kl,
                               # 'train_nll': '%.4f' % epoch_train_nll
                               'val_loss': '%.4f' % epoch_val_loss,
                               'val_acc': '%.4f' % epoch_val_acc
                               }
                              )
                per_epoch_time.append(time.time() - start)

                # Saving checkpoint
                ckpt_dir = os.path.join(save_folder, "RUN_")
                # './results/config_demo-exp2023-11-11/RUN_'
                if not os.path.exists(ckpt_dir):
                    os.makedirs(ckpt_dir)
                ckpt_path = '{}.pkl'.format(ckpt_dir + "/epoch_" + str(epoch))
                # './results/config_demo-exp2023-11-11/RUN_/epoch_11.pkl'
                torch.save(model.state_dict(), ckpt_path)
                files = glob.glob(ckpt_dir + '/*.pkl')
                for file in files:
                    if file.split('_')[-1][0] == 'a':
                        continue
                    epoch_nb = file.split('_')[-1]
                    epoch_nb = int(epoch_nb.split('.')[0])
                    if epoch_nb < epoch - 1:
                        os.remove(file)

                # record the best loss and epoch number
                epoch_val_acc = epoch_val_acc.item()
                epoch_train_acc = epoch_train_acc.item()
                if best_val_acc < epoch_val_acc:
                    if os.path.exists(f'{ckpt_dir}/best_val_epoch{best_val_epoch}_acc{round(best_val_acc, 4)}.pkl'):
                        os.remove(f'{ckpt_dir}/best_val_epoch{best_val_epoch}_acc{round(best_val_acc, 4)}.pkl')
                    best_val_acc = epoch_val_acc
                    best_val_epoch = epoch
                    best_val_ckpt_path = f'{ckpt_dir}/best_val_epoch{best_val_epoch}_acc{round(best_val_acc, 4)}.pkl'
                    torch.save(model.state_dict(), best_val_ckpt_path)
                if best_train_acc < epoch_train_acc:
                    if os.path.exists(
                            f'{ckpt_dir}/best_train_epoch{best_train_epoch}_acc{round(best_train_acc, 4)}.pkl'):
                        os.remove(f'{ckpt_dir}/best_train_epoch{best_train_epoch}_acc{round(best_train_acc, 4)}.pkl')
                    best_train_acc = epoch_train_acc
                    best_train_epoch = epoch
                    best_train_ckpt_path = f'{ckpt_dir}/best_train_epoch{best_train_epoch}_acc{round(best_train_acc, 4)}.pkl'
                    torch.save(model.state_dict(), best_train_ckpt_path)

                scheduler.step(epoch_val_acc)
                if optimizer.param_groups[0]['lr'] < args.min_lr:
                    t.write("\n!! LR SMALLER OR EQUAL TO MIN LR THRESHOLD.")
                    break
        t.close()  # close tqdm bar
    except KeyboardInterrupt:
        print('\n' + '-' * 89)
        print('Exiting from training early because of KeyboardInterrupt')
    # ======================================================================================= #
    test_loss, _ = evaluate_network(model, device, test_loader, args, epoch)
    train_loss, _ = evaluate_network(model, device, train_loader, args, epoch)
    print("Test Loss: {:.4f}".format(test_loss))
    print("Train Loss: {:.4f}".format(train_loss))
    print("Convergence Time (Epochs): {:.4f}".format(epoch))
    print("TOTAL TIME TAKEN: {:.4f}s".format(time.time() - start0))
    print("AVG TIME PER EPOCH: {:.4f}s".format(np.mean(per_epoch_time)))
    # ======================================================================================= #
    writer.close()

    # ===== message sender ===== #
    from SendMsg import sendMsg

    sendMsg()
