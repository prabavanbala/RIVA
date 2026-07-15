import argparse
import time
from sklearn.metrics import roc_auc_score
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib as mpl
from data.my_dataset import SimDataset2D, SimDataset1D, SimDataset2D_unaligned
from modules.RIVA import RIVA
from utils.args import arg_parse
from utils.metrics import nll_gaussian, kl_categorical_uniform, edge_accuracy

from data.diffusion_amortized_dataset import DiffusionAmortizedDataset


# ######### #
params = {
    'font.family': 'Times New Roman',
    'figure.figsize': (5.0, 5.0),
    'axes.labelsize': 'x-large',
    'axes.titlesize': 'xx-large',
    'xtick.labelsize': 'large',
    'ytick.labelsize': 'large',
    'legend.loc': 'best',
    'legend.fontsize': 'large'
}
mpl.rcParams.update(params)


# ######### #


def evaluate_network(model, device, test_loader, epoch):
    model.eval()
    # model.eval()
    epoch_test_loss = 0
    epoch_test_acc = 0

    # Initialize lists to safely collect all batches
    all_outputs = []
    all_adjs = []
    all_targets = []
    all_relations = []

    with (torch.no_grad()):
        for batch_idx, (batch_feats, batch_targets, batch_relations) in enumerate(test_loader):
            batch_feats, batch_targets, batch_relations = batch_feats.to(device), batch_targets.to(
                device), batch_relations.to(device)
            if args.dataset == "diffusion_amortized":
                # Average the observed trajectory
                #batch_feats = batch_feats.mean(dim=1)          # [B,N,1]
            
                # Predict the future trajectory
                batch_feats = batch_feats.squeeze(-1)      
                batch_feats = batch_feats.permute(0,2,1) #B,N,T
                batch_targets = batch_targets.squeeze(-1)     
                batch_targets = batch_targets.permute(0,2,1)

            #if batch_feats.dim() == 4:
                #batch_feats = batch_feats[:, -1, :, :]
                #batch_targets = batch_targets[:, -1, :, :]
                #B, T, N, F = batch_feats.shape
                #batch_feats = batch_feats.reshape(B * T, N, F)
                #batch_feats = batch_feats[:, -1]
                #batch_targets = batch_targets[:, -1]

            output, prob, g_adj, logits = model(batch_feats, epoch)
            # output, g = model(batch_feats)

            #pred_adj = prob[:,:,:,1] #temp
            pred_adj_prob = prob[:,:,:,0]

            loss_nll = nll_gaussian(output, batch_targets,variance=args.variance)
            loss_kl = kl_categorical_uniform(prob, num_nodes=args.num_nodes)
            loss = loss_nll + loss_kl

            # output, g = model(batch_feats)
            # loss = nn.MSELoss()(output, batch_targets)

            epoch_test_loss += loss.detach().item()
            epoch_test_acc += edge_accuracy(g_adj, batch_relations)

            #if batch_idx == 0:
            #    pred_output = output
            #    pred_adj = g_adj
            #else:
            #    pred_output = torch.cat([pred_output, output], dim=0)
            #    pred_adj = torch.cat([pred_adj, g_adj], dim=0) otherwise only last dim

            # Collect everything across all batches
            all_outputs.append(output.cpu())
            all_adjs.append(pred_adj_prob.cpu())
            #all_adjs.append(g_adj.cpu())
            all_targets.append(batch_targets.cpu())
            all_relations.append(batch_relations.cpu())

        # Concatenate everything after the loop finishes
        pred_output = torch.cat(all_outputs, dim=0)
        pred_adj = torch.cat(all_adjs, dim=0)
        true_targets = torch.cat(all_targets, dim=0)
        true_relations = torch.cat(all_relations, dim=0)

        epoch_test_loss /= len(test_loader)
        epoch_test_acc /= len(test_loader)

        print('\rTest set: Average loss: {:.4f}, Accuracy: {:.2f}\t'.format(
            epoch_test_loss, epoch_test_acc))
        #mse = torch.mean((pred_output - batch_targets) ** 2)
        mse = torch.mean((pred_output - true_targets) ** 2) #for full set
        # mse1 = myMSE(pred_output, batch_targets)

        #made it binary
        #auc = roc_auc_score((np.array(batch_relations.cpu()).flatten()> 0.5).astype(int), np.array(pred_adj.cpu()).flatten())
        y_true = (true_relations.numpy().flatten() > 0.5).astype(int) 
        y_score = pred_adj.numpy().flatten()

        print("AUC shapes:")
        print("pred:", pred_adj.shape)
        print("true:", true_relations.shape)
        print("pred range:", pred_adj.min().item(), pred_adj.max().item())
        print("true unique:", torch.unique(true_relations))
        auc = roc_auc_score(y_true, y_score)

    # return pred_output, pred_adj, epoch_test_loss, epoch_test_acc
    return pred_output, pred_adj, epoch_test_loss, epoch_test_acc, mse, auc


if __name__ == '__main__':
    # torch versions
    print('torch version: ' + torch.__version__)
    print('cuda  version: ' + torch.version.cuda)
    print('cudnn version: ' + str(torch.backends.cudnn.version()))
    print('device name  : ' + torch.cuda.get_device_name(0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = torch.device("cpu")
    print(f'device : {device}')

    # torch.set_default_tensor_type('torch.cuda.FloatTensor')
    # ================================================================================================= #
    # get parameters from args
    config = argparse.ArgumentParser(description='config path.')
    config.add_argument('--cfg', dest='cfg', type=str, default='cfg_default_unaligned',
                        help='name of parameter configs.')
    config.add_argument('--ckpt_type', dest='ckpt_type', type=str, default='best_val',
                        help='choose which .ckpt to test. {best_val, best_train}')
    args = arg_parse(config.parse_args().cfg)
    # ================================================================================================= #
    # set seeds
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = True
    torch.cuda.empty_cache()

    # load data
    if args.dataset in ['kuramoto5', 'kuramoto10']:
        test_loader = DataLoader(
            SimDataset1D(dataset=args.dataset, flag='test', field=args.field, lable_length=args.pred_steps),
            batch_size=SimDataset1D(dataset=args.dataset).__len__(), shuffle=False,
            generator=torch.Generator(device='cpu'))
    elif args.dataset in ['kuramoto5']:
        test_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='test', field=args.field, dim=args.dim,
                         lable_length=args.pred_steps),
            batch_size=SimDataset2D(dataset=args.dataset).__len__(), shuffle=False,
            generator=torch.Generator(device='cpu'))
    elif args.dataset == 'diffusion_amortized':
        data_path = args.data_path
        def make_loader(flag):
            return DataLoader(
                DiffusionAmortizedDataset(
                    data_path,
                    flag=flag,
                    input_length=args.input_length,
                    label_length=args.pred_steps
                ),
                batch_size=args.batch_size,
                shuffle=False,
                generator=torch.Generator(device='cpu')
            )
    
        train_loader = make_loader('train')
        val_loader = make_loader('valid')
        test_loader = make_loader('test')
    elif args.dataset in ['unaligned']:
        train_loader = DataLoader(
            SimDataset2D_unaligned(dataset=args.dataset, flag='train', field=args.field, dim=args.dim,
                                   lable_length=args.pred_steps),
            batch_size=SimDataset2D_unaligned(dataset=args.dataset, flag='train').__len__(), shuffle=False,
            generator=torch.Generator(device='cpu'))
        val_loader = DataLoader(
            SimDataset2D_unaligned(dataset=args.dataset, flag='valid', field=args.field, dim=args.dim,
                                   lable_length=args.pred_steps),
            batch_size=SimDataset2D_unaligned(dataset=args.dataset, flag='valid').__len__(), shuffle=False,
            generator=torch.Generator(device='cpu'))
        test_loader = DataLoader(
            SimDataset2D_unaligned(dataset=args.dataset, flag='test', field=args.field, dim=args.dim,
                                   lable_length=args.pred_steps),
            batch_size=SimDataset2D_unaligned(dataset=args.dataset, flag='test').__len__(), shuffle=False,
            generator=torch.Generator(device='cpu'))

    ckpt_content_path = 'results/cfg_diffusion_amortized-diffusion_amortized-locx-exp2026-07-10/RUN_/best_val_epoch52_loss2.3282.pkl'
    pred_path = './results/predictions/' + ckpt_content_path.split('/')[1]
    ckpt_path = './' + ckpt_content_path

    model = RIVA(args.num_nodes, args.input_dim, args.hid_dim, args.output_dim, args.pred_steps,
                     args.num_heads,
                     args.enc_emb_type, args.enc_num_layers, args.tau, args.dec_num_layers, residual=args.residual,
                     PE=args.PE, predictor_type=args.predictor)
    model.load_state_dict(torch.load(ckpt_path))
    model.to(device)

    start = time.time()  # used for record time for each epoch.
    # pred_output, pred_adj, test_loss, test_acc = evaluate_network(model, device, test_loader, 0)
    pred_output, pred_adj, test_loss, test_acc, mse, auc = evaluate_network(model, device, test_loader, 0)

    print('=' * 80)
    print("TOTAL TIME TAKEN: {:.4f}s".format(time.time() - start))
    print("Test Accuracy: {:.4f}".format(test_acc))
    print("Test Loss: {:.4f}".format(test_loss))
    print('Test MSE: {:.4f}'.format(mse))
    #print('Test ACC: {:.4f}'.format(auc)) #mistake?
    print('Test AUC: {:.4f}'.format(auc))
    print('=' * 80)
    print(mse)
    # SAVE RESULTS
    # np.save(pred_path + '.npy', pred_output)
    # np.save(pred_path + '-g.npy', pred_adj)

