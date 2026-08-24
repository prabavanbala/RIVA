import argparse
import glob
import os
import time
from datetime import datetime
import numpy as np
import torch
from tensorboardX import SummaryWriter
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from data.my_dataset import SimDataset2D, SimDataset1D, SimDataset2D_unaligned
from modules.RIVA import RIVA
from utils.args import arg_parse
from utils.metrics import nll_gaussian, kl_categorical_uniform
from utils.utils import set_seeds

from sklearn.metrics import roc_auc_score
import numpy as np

'''
train function
'''


def train_epoch(model, optimizer, device, train_loader, epoch):
    model.train()
    epoch_loss = 0
    epoch_train_acc = 0
    epoch_kl = 0
    epoch_nll = 0
    for batch_idx, (batch_feats, batch_targets, batch_relations) in enumerate(train_loader):
        batch_feats, batch_targets, batch_relations = batch_feats.to(device), batch_targets.to(
            device), batch_relations.to(device)

        optimizer.zero_grad()
        # model.forward()
        output, prob, g_adj = model(batch_feats)

        if batch_idx == 0:
            mask = ~torch.eye(args.num_nodes, dtype=torch.bool, device=batch_relations.device)
        
            edge_prob = prob[..., 0]
        
            true_edges = batch_relations[:, mask]
            pred_edges = edge_prob[:, mask]
        
            '''print(
                "edge:",
                pred_edges[true_edges == 1].mean().item(),
                "non-edge:",
                pred_edges[true_edges == 0].mean().item(),
                "true edge density:", true_edges.float().mean().item(),
                "prob std:",
                prob[...,0].std().item(),
                "min:",
                prob[...,0].min().item(),
                "max:",
                prob[...,0].max().item()
            )'''
        
        # output, g = model(batch_feats)

        loss_nll = nll_gaussian(output, batch_targets, variance=args.variance)
        loss_kl = kl_categorical_uniform(prob, num_nodes=args.num_nodes)
        # loss_kl = kl_categorical_uniform(g_adj, num_nodes=args.num_nodes)
        loss = loss_nll + 0.5 * loss_kl

        # backward and update optimizer
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        epoch_kl += loss_kl.item()
        epoch_nll += loss_nll.item()

    epoch_loss /= len(train_loader)
    epoch_kl /= len(train_loader)
    epoch_nll /= len(train_loader)

    return optimizer, epoch_loss, epoch_train_acc, epoch_kl, epoch_nll


def evaluate_network(model, device, test_loader, epoch):
    model.eval()
    # model.eval()
    epoch_test_loss = 0
    epoch_test_acc = 0
    epoch_kl = 0
    epoch_nll = 0

    all_preds = []
    all_targets = []
    
    with (torch.no_grad()):
        for batch_idx, (batch_feats, batch_targets, batch_relations) in enumerate(test_loader):
            batch_feats, batch_targets, batch_relations = batch_feats.to(device), batch_targets.to(
                device), batch_relations.to(device)

            output, prob, g_adj = model(batch_feats)

            if batch_idx == 0 and epoch % 20 == 0:
                edge_prob = prob[..., 0]
            
                print(
                    f"edge_mean={edge_prob.mean():.4f} "
                    f"std={edge_prob.std():.4f} "
                    f"min={edge_prob.min():.4f} "
                    f"max={edge_prob.max():.4f}"
                )

            loss_nll = nll_gaussian(output, batch_targets, variance=args.variance)
            loss_kl = kl_categorical_uniform(prob, num_nodes=args.num_nodes)
            loss = loss_nll + 0.5 * loss_kl

            epoch_test_loss += loss.item()
            epoch_kl += loss_kl.item()
            epoch_nll += loss_nll.item()

            # -----------------------------
            # Collect graph predictions
            # -----------------------------
            edge_prob = prob[..., 0]

            all_preds.append(edge_prob.detach().cpu().numpy())
            all_targets.append(batch_relations.detach().cpu().numpy())

        epoch_test_loss /= len(test_loader)
        epoch_kl /= len(test_loader)
        epoch_nll /= len(test_loader)

    # -----------------------------
    # Graph AUC
    # -----------------------------
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)


    # remove self edges
    mask = ~np.eye(args.num_nodes, dtype=bool)

    pred = all_preds[:, mask]
    target = all_targets[:, mask]


    pred = pred.reshape(-1)
    target = target.reshape(-1)

    pred_T = all_preds.transpose(0, 2, 1)
    pred_T = pred_T[:, mask].reshape(-1)


    if len(np.unique(target)) == 2:
        graph_auc = roc_auc_score(
            target.astype(np.int32),
            pred
        )
        graph_auc_T = roc_auc_score(target.astype(np.int32), pred_T)
    else:
        graph_auc = None
        graph_auc_T = None


    print(
        f"Validation Epoch {epoch}: "
        f"Loss={epoch_test_loss:.4f}, "
        f"NLL={epoch_nll:.4f}, "
        f"KL={epoch_kl:.4f}, "
        f"AUC={graph_auc}, "
        f"AUC_T={graph_auc_T}"
    )
    '''
    if batch_idx == 0:
        print("Prediction symmetry:",
            torch.mean((prob[...,0] - prob[...,0].transpose(1,2)).abs()).item())
        
        print("Target symmetry:",
            torch.mean((batch_relations - batch_relations.transpose(1,2)).abs()).item())
    
        pred_adj_2 = (prob[...,0] > 0.5).float()
        
        print("Predicted density:", pred_adj_2.mean().item())

        sym_logits = (model.encoder.last_logits[..., 0] -
                  model.encoder.last_logits[..., 0].transpose(1,2)).abs().mean()

        sym_prob = (prob[...,0] -
                    prob[...,0].transpose(1,2)).abs().mean()
    
        print("Encoder logits symmetry:", sym_logits.item())
        print("Prob symmetry:", sym_prob.item())
'''
    return epoch_test_loss, epoch_test_acc, graph_auc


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
    config.add_argument('--cfg', dest='cfg', type=str, default='cfg_default',
                        help='name of parameter configs.')
    args = arg_parse(config.parse_args().cfg)

    # set seeds
    set_seeds(args.seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = True
    torch.cuda.empty_cache()

    # load data
    if args.dataset in ['kuramoto5', 'kuramoto10']:
        train_loader = DataLoader(
            SimDataset1D(dataset=args.dataset, flag='train', field=args.field, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        val_loader = DataLoader(
            SimDataset1D(dataset=args.dataset, flag='valid', field=args.field, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        test_loader = DataLoader(
            SimDataset1D(dataset=args.dataset, flag='test', field=args.field, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
    elif args.dataset in ['kuramoto5', 'diffusion10', 'diffusion5', 'sde_test', 'diffusion5_sde', 'diffusion5_a_sde_0.2', 'diffusion5_a_sde_0.05', 'diffusion5_b_sde_0.2', 'sde_diffusion5_s0.0_b200', 'sde_diffusion5_s0.0_b500', 'sde_diffusion5_s0.01_b200', 'sde_diffusion5_s0.01_b500', 'sde_diffusion5_s0.05_b200', 'sde_diffusion5_s0.05_b500', 'sde_diffusion5_s0.1_b200', 'sde_diffusion5_s0.1_b500', 'sde_diffusion5_s0.2_b200', 'sde_diffusion5_s0.2_b500', 'sde_diffusion5_s0.5_b200', 'sde_diffusion5_s0.5_b500', 'sde_diffusion5_s1.0_b200', 'sde_diffusion5_s1.0_b500', 'sde_diffusion5_s2.0_b200', 'sde_diffusion5_s2.0_b500', 'sde_diffusion5_s4.0_b200', 'sde_diffusion5_s4.0_b500']:
        train_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='train', field=args.field, dim=args.dim, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        val_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='valid', field=args.field, dim=args.dim, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        test_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='test', field=args.field, dim=args.dim, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
    elif args.dataset in ['unaligned']:
        train_loader = DataLoader(
            SimDataset2D_unaligned(dataset=args.dataset, flag='train', field=args.field, dim=args.dim,
                         lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        val_loader = DataLoader(
            SimDataset2D_unaligned(dataset=args.dataset, flag='valid', field=args.field, dim=args.dim,
                         lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        test_loader = DataLoader(
            SimDataset2D_unaligned(dataset=args.dataset, flag='test', field=args.field, dim=args.dim,
                         lable_length=args.pred_steps),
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
    model = RIVA(args.num_nodes, args.input_dim, args.hid_dim, args.output_dim, args.pred_steps,
                     args.num_heads, args.enc_emb_type, args.enc_num_layers, args.tau, args.dec_num_layers,
                     residual=args.residual,
                     PE=args.PE, prop=args.prop, predictor_type=args.predictor)
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.init_lr, weight_decay=args.weight_decay)
    # optimizer = optim.Adam(model.parameters())
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                     factor=args.lr_reduce_factor,
                                                     patience=args.lr_schedule_patience,
                                                     verbose=True)
    # train process
    # At any point you can hit Ctrl + C to break out of training early.
    writer = SummaryWriter(log_dir=save_folder + 'log/')
    epoch_train_losses, epoch_val_losses = [], []
    epoch_train_accs, epoch_val_accs = [], []
    epoch_train_kls, epoch_train_nlls = [], []
    graph_auc = []
    per_epoch_time = []
    best_train_loss = 9.9e7
    best_train_epoch = 0
    best_val_loss = 9.9e7
    best_val_epoch = 0
    best_val_auc = -1.0
    best_val_auc_epoch = 0
    start0 = time.time()
    try:
        with tqdm(range(args.num_epochs),position=0) as t:
            for epoch in t:
                t.set_description(f'Epoch {epoch + 1}/{args.num_epochs}')
                start = time.time()  # used for record time for each epoch.
                optimizer, epoch_train_loss, epoch_train_acc, epoch_train_kl, epoch_train_nll = train_epoch(model,
                                                                                                            optimizer,
                                                                                                            device,
                                                                                                            train_loader,
                                                                                                            epoch)
                print('\r')
                epoch_val_loss, epoch_val_acc, graph_auc = evaluate_network(model, device, val_loader, epoch)

                epoch_train_losses.append(epoch_train_loss)
                epoch_val_losses.append(epoch_val_loss)
                epoch_train_accs.append(epoch_train_acc)
                epoch_val_accs.append(epoch_val_acc)
                epoch_train_kls.append(epoch_train_kl)
                epoch_train_nlls.append(epoch_train_nll)
                #graph_auc.append(graph_auc)

                writer.add_scalar('train/_loss', epoch_train_loss, epoch)
                writer.add_scalar('val/_loss', epoch_val_loss, epoch)
                writer.add_scalar('train/_kl', epoch_train_kl, epoch)
                writer.add_scalar('train/_nll', epoch_train_nll, epoch)
                # writer.add_scalar('test/_acc', epoch_test_acc, epoch)
                writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch)

                t.set_postfix({'t': '%.2f' % (time.time() - start), #time
                               'lr': '%.4e' % optimizer.param_groups[0]['lr'],
                               't_l': '%.4f' % epoch_train_loss, #train_loss
                               'v_l': '%.4f' % epoch_val_loss, #val_loss
                               't_kl': '%.4f' % epoch_train_kl, #train_kl
                               't_nll': '%.4f' % epoch_train_nll} #train_nll
                              )
                per_epoch_time.append(time.time() - start)

                # Saving checkpoint
                ckpt_dir = os.path.join(save_folder, "RUN_")
                if not os.path.exists(ckpt_dir):
                    os.makedirs(ckpt_dir)
                ckpt_path = '{}.pkl'.format(ckpt_dir + "/epoch_" + str(epoch))
                torch.save(model.state_dict(), ckpt_path)

                files = glob.glob(ckpt_dir + '/*.pkl')
                for file in files:
                    if file.split('_')[-1][0] in ['l', 'a']:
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
                if best_val_auc < graph_auc:
                    if os.path.exists(
                            f'{ckpt_dir}/best_val_epoch{best_val_auc_epoch}_auc{round(best_val_auc, 4)}.pkl'):
                        os.remove(f'{ckpt_dir}/best_val_epoch{best_val_auc_epoch}_auc{round(best_val_auc, 4)}.pkl')
                
                    best_val_auc = graph_auc
                    best_val_auc_epoch = epoch
                
                    best_val_auc_ckpt_path = (
                        f'{ckpt_dir}/best_val_epoch{best_val_auc_epoch}_auc{round(best_val_auc, 4)}.pkl'
                    )
                
                    torch.save(model.state_dict(), best_val_auc_ckpt_path)

                scheduler.step(epoch_val_loss)
                if optimizer.param_groups[0]['lr'] < args.min_lr:
                    print("\n!! LR SMALLER OR EQUAL TO MIN LR THRESHOLD.")
                    break
        t.close()
    except KeyboardInterrupt:
        print('\n' + '-' * 89)
        print('Exiting from training early because of KeyboardInterrupt')
    # ======================================================================================= #
    # test_loss, _ = evaluate_network(model, device, test_loader, epoch)
    # train_loss, _ = evaluate_network(model, device, train_loader, epoch)
    # print("Test Loss: {:.4f}".format(test_loss))
    # print("Train Loss: {:.4f}".format(train_loss))
    print("Convergence Time (Epochs): {:.4f}".format(epoch))
    print("TOTAL TIME TAKEN: {:.4f}s".format(time.time() - start0))
    print("AVG TIME PER EPOCH: {:.4f}s".format(np.mean(per_epoch_time)))
    # ======================================================================================= #
    writer.close()
