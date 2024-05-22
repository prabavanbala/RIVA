import argparse
import glob
import os
import sys
import time
from datetime import datetime
from torchsummary import summary
import numpy as np
import torch
from tensorboardX import SummaryWriter
from torch import optim, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.my_dataset import SimDataset2D, SimDataset1D
from modules.RIVA import RIVA_heter

from utils.args import arg_parse
from utils.metrics import edge_accuracy, edge_tot_pearson

from utils.utils import set_seeds

'''
train function
'''


def train_epoch(model, optimizer, device, train_loader, args, epoch):
    model.train()
    epoch_loss = 0
    epoch_train_acc = 0
    epoch_edge = 0
    epoch_output = 0
    for batch_idx, (batch_feats, batch_targets, batch_relations) in enumerate(train_loader):
        batch_feats, batch_targets, batch_relations = batch_feats.to(device), batch_targets.to(
            device), batch_relations.to(device)

        optimizer.zero_grad()
        # model.forward()
        output, g_adj = model(batch_feats)

        loss_edge = nn.MSELoss()(g_adj, batch_relations)
        loss_output = args.variance * nn.MSELoss()(output, batch_targets)
        # loss_output = nn.MSELoss()(output, batch_targets) / args.variance
        loss = loss_edge + loss_output

        # backward and update optimizer
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        epoch_edge += loss_edge.item()
        epoch_output += loss_output.item()
        epoch_train_acc += edge_tot_pearson(g_adj, batch_relations)
    # epoch_loss /= (batch_idx + 1)
    # epoch_train_acc /= (batch_idx + 1)
    epoch_loss /= len(train_loader)
    epoch_edge /= len(train_loader)
    epoch_output /= len(train_loader)
    epoch_train_acc /= len(train_loader)

    # for name, parms in model.named_parameters():
    #     print('-->name:', name, '-->grad_requirs:', parms.requires_grad, '--weight', torch.mean(parms.data),
    #           ' -->grad_value:', torch.mean(parms.grad))
    return optimizer, epoch_loss, epoch_train_acc, epoch_edge, epoch_output


def evaluate_network(model, device, test_loader, args, epoch):
    model.eval()
    # model.eval()
    epoch_test_loss = 0
    epoch_test_acc = 0
    epoch_edge = 0
    epoch_output = 0
    with (torch.no_grad()):
        for batch_idx, (batch_feats, batch_targets, batch_relations) in enumerate(test_loader):
            batch_feats, batch_targets, batch_relations = batch_feats.to(device), batch_targets.to(
                device), batch_relations.to(device)

            # model.forward()
            output, g_adj = model(batch_feats)

            loss_edge = nn.MSELoss()(g_adj, batch_relations)
            loss_output = args.variance * nn.MSELoss()(output, batch_targets)
            # loss_output = nn.MSELoss()(output, batch_targets) / args.variance
            loss = loss_edge + loss_output

            epoch_test_loss += loss.detach().item()
            epoch_test_acc += edge_tot_pearson(g_adj, batch_relations)

        # epoch_test_loss /= (batch_idx + 1)
        # epoch_test_acc /= (batch_idx + 1)
        epoch_test_loss /= len(test_loader)
        epoch_edge += loss_edge.item()
        epoch_output += loss_output.item()
        epoch_test_acc /= len(test_loader)

        # print('\rTest set: Average loss: {:.4f}, Accuracy: {:.2f}\t'.format(
        #     epoch_test_loss, epoch_test_acc))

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
    config.add_argument('--cfg', dest='cfg', type=str, default='cfg_default_sup',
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
    save_folder = '{}{}-{}-{}{}-exp{}(pred{}-pe{})/'.format(args.result_path, config.parse_args().cfg, args.dataset,
                                                            args.field,
                                                            args.dim, timestamp,
                                                            args.pred_steps,
                                                            args.PE)  # './results/config_demo-exp2023-11-11/'
    if not os.path.exists(save_folder):
        os.mkdir(save_folder)
    print(f'results save folder: {save_folder}')

    # define model & optimizer
    model = RIVA_heter(args.num_nodes, args.input_dim, args.hid_dim, args.output_dim, args.pred_steps,
                         args.num_heads, args.enc_emb_type, args.enc_num_layers, args.tau, args.dec_num_layers,
                         residual=args.residual,
                         PE=args.PE, prop=args.prop, predictor_type=args.predictor)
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
    epoch_train_accs, epoch_val_accs = [], []
    epoch_train_edges, epoch_train_outputs = [], []
    per_epoch_time = []
    best_train_loss = np.inf
    best_train_epoch = 0
    best_val_loss = np.inf
    best_val_epoch = 0
    start0 = time.time()
    try:
        with tqdm(range(args.num_epochs)) as t:
            for epoch in t:

                t.set_description(f'Epoch:')

                start = time.time()  # used for record time for each epoch.
                #  return optimizer, epoch_loss, epoch_train_acc, epoch_edge, epoch_output
                optimizer, epoch_train_loss, epoch_train_acc, epoch_train_edge, epoch_train_output = train_epoch(model,
                                                                                                                 optimizer,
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
                epoch_train_edges.append(epoch_train_edge)
                epoch_train_outputs.append(epoch_train_output)

                writer.add_scalar('train/_loss', epoch_train_loss, epoch)
                writer.add_scalar('val/_loss', epoch_val_loss, epoch)
                writer.add_scalar('train/_edge', epoch_train_edge, epoch)
                writer.add_scalar('train/_output', epoch_train_output, epoch)
                writer.add_scalar('test/_acc', epoch_val_acc, epoch)
                writer.add_scalar('train/_acc', epoch_train_acc, epoch)

                writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch)

                t.set_postfix({'time': '%.2f' % (time.time() - start),
                               'lr': '%.4e' % optimizer.param_groups[0]['lr'],
                               'train_loss': '%.4f' % epoch_train_loss,
                               'val_loss': '%.4f' % epoch_val_loss,
                               'train_edge': '%.4f' % epoch_train_edge,
                               'train_output': '%.4f' % epoch_train_output,
                               'train_acc': '%.4f' % epoch_train_acc,
                               'val_acc': '%.4f' % epoch_val_acc}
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
                    if file.split('_')[-1][0] == 'l':
                        continue

                    epoch_nb = file.split('_')[-1]
                    epoch_nb = int(epoch_nb.split('.')[0])
                    if epoch_nb < epoch - 1:
                        os.remove(file)
                # './results/config_demo-exp2023-11-11/RUN_/best_train_epoch5_loss1.3.pkl '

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

                # scheduler.step(epoch_val_loss)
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
