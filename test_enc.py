import argparse
import time
from sklearn import metrics
from sklearn.metrics import roc_auc_score, precision_score, recall_score, accuracy_score
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import matplotlib as mpl
import matplotlib.pyplot as plt
from data.my_dataset import SimDataset2D, SimDataset1D
from modules.Encoder import Encoder
from utils.args import arg_parse
from utils.metrics import nll_gaussian, kl_categorical_uniform, mse, edge_accuracy, edge_tot_pearson, edge_sam_pearson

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


def evaluate_network(model, device, test_loader, args, epoch=0):
    model.eval()
    epoch_adj_loss = 0
    epoch_output_loss = 0
    epoch_test_loss = 0
    epoch_test_acc = 0

    with (torch.no_grad()):
        for batch_idx, (batch_feats, batch_targets, batch_relations) in enumerate(test_loader):
            batch_feats, batch_targets, batch_relations = batch_feats.to(device), batch_targets.to(
                device), batch_relations.to(device)

            output, adjs = model(batch_feats)

            # adj loss
            adj_loss = nn.MSELoss()(adjs, batch_relations)
            epoch_adj_loss += adj_loss.detach().item()

            # adj accuracy(edge_accuracy for discrete data and pearson for continuous data)
            # epoch_test_acc += edge_accuracy(adjs, batch_relations)
            epoch_test_acc += edge_tot_pearson(adjs, batch_relations)

            # output loss
            if args.pred_steps == output.shape[-1]:
                output_loss = nn.MSELoss()(output, batch_targets)
                epoch_output_loss += output_loss.detach().item()
            else:
                output_loss = 0
                epoch_output_loss += output_loss

            # total loss
            epoch_test_loss += (output_loss + adj_loss)

        epoch_adj_loss /= len(test_loader)
        epoch_output_loss /= len(test_loader)
        epoch_test_loss /= len(test_loader)
        epoch_test_acc /= len(test_loader)

    return adjs, output, epoch_adj_loss, epoch_output_loss, epoch_test_loss, epoch_test_acc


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
    config.add_argument('--cfg', dest='cfg', type=str, default='cfg_default_enc',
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
    if args.dataset.split("_")[0] in ['kuramoto5', 'kuramoto10']:
        test_loader = DataLoader(
            SimDataset1D(dataset=args.dataset, flag='test', field=args.field, input_length=args.input_dim,
                         lable_length=args.pred_steps),
            batch_size=SimDataset1D(dataset=args.dataset, flag='test').__len__(), shuffle=False,
            generator=torch.Generator(device='cpu'))
    else:
        test_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='test', field=args.field, dim=args.dim,
                         input_length=args.input_dim, lable_length=args.pred_steps),
            batch_size=SimDataset2D(dataset=args.dataset, flag='test').__len__(), shuffle=False,
            generator=torch.Generator(device='cpu'))
    ckpt_content_path = 'results_enc/cfg_default_enc-springs10_rain-locx-exp2024-03-01(exp)/RUN_/best_val_epoch490_acc0.9853.pkl'
    pred_path = './results_enc/predictions/' + ckpt_content_path.split('/')[1]
    ckpt_path = './' + ckpt_content_path

    model = Encoder(args.num_nodes, args.input_dim, args.hid_dim, args.output_dim, args.num_heads,
                    args.enc_emb_type, args.enc_num_layers, args.pred_steps, args.dropout, args.tau,
                    residual=args.residual)
    model.load_state_dict(torch.load(ckpt_path))
    model.to(device)

    start = time.time()  # used for record time for each epoch.
    # pred_output, pred_adj, test_loss, test_acc = evaluate_network(model, device, test_loader, 0)
    pred_adj, pred_output, test_adj_loss, test_output_loss, test_loss, test_acc = evaluate_network(model, device,
                                                                                                   test_loader, args, 0)
    # calculate sample accuracy and loss
    _, _, real_adj = next(iter(test_loader))
    test_sam_acc = edge_sam_pearson(pred_adj, real_adj)
    # =================================================================#
    print('=' * 80)
    print("TOTAL TIME TAKEN: {:.4f}s".format(time.time() - start))
    print("Test  Loss: {:.4f}".format(test_loss))
    print("Test Adj Loss: {:.4f}".format(test_adj_loss))
    print("Test Output Loss: {:.4f}".format(test_output_loss))
    print("Test Total Accuracy: {:.4f}".format(test_acc))
    print("Test Sample Accuracy: {:.4f}".format(test_sam_acc))
    print('=' * 80)
    # =================================================================#

    # SAVE RESULTS
    # np.save(pred_path + '.npy', pred_output)
    # np.save(pred_path + '-g.npy', pred_adj)

    # ############################################################################# #
    # Analyse
    # pred_output = pred_output.cpu()
    # pred_adj = pred_adj.cpu()
    # pred_adj = pred_adj - np.eye(args.num_nodes)
    # pred_adj[pred_adj < 0.0] = 0
    #
    # data_test = next(iter(test_loader))
    # test_output = data_test[1].cpu()
    # test_adj = data_test[2].cpu()
    #
    # # !
    # # pred_adj = pred_adj + test_adj
    # # pred_adj[pred_adj > 1.0] = 1.0
    #
    # # ############################## PLOT ####################################### #
    # # fig, axs = plt.subplots(nrows=1, ncols=args.num_nodes+2)
    # fig, axs = plt.subplots(nrows=1 + np.int_(args.num_nodes / 5), ncols=args.num_nodes)
    # idx = 8
    # for i in range(args.num_nodes):
    #     axs[np.int_(i / 5), i % 5].plot(pred_output[idx, i, :], 'r', label='pred')
    #     axs[np.int_(i / 5), i % 5].plot(test_output[idx, i, :], 'b', label='real')
    #
    # # axs[args.num_nodes].matshow(pred_adj[idx, ...], label='pred_adj')
    # # axs[args.num_nodes + 1].matshow(test_adj[idx, ...], label='test_adj')
    # axs[np.int_(args.num_nodes / 5), 0].matshow(pred_adj[idx, ...], label='pred_adj')
    # axs[np.int_(args.num_nodes / 5), 1].matshow(test_adj[idx, ...], label='test_adj')
    # # relation matrix propagation
    #
    # g_pow2 = np.matmul(test_adj[idx, ...], test_adj[idx, ...])
    # g_pow3 = np.matmul(g_pow2, test_adj[idx, ...])
    # g_pow2[g_pow2 > 1] = 1
    # g_pow3[g_pow3 > 1] = 1
    # axs[np.int_(args.num_nodes / 5), 2].matshow(g_pow2, label='test_adj^2')
    # axs[np.int_(args.num_nodes / 5), 3].matshow(g_pow3, label='test_adj^3')
    #
    # # plt.legend()
    # # plt.show()
    #
    # # Calculate mse for every node in single sample #
    # errors = []
    # for i in range(args.num_nodes):
    #     tmp = np.sum(np.square((np.array(test_output[idx, i, :]) - np.array(pred_output[idx, i, :]))))
    #     errors.append(tmp / args.pred_steps)
    #
    # print(f'errors:{errors}')
    #
    # # ############################################################################# #
    # # ROC curve and AUC calculation #
    # # past: calculate auc of one single sample
    # # g_pred = pred_adj[idx, ...].flatten()
    # # g_real = test_adj[idx, ...].flatten()
    #
    # # NEW: calculate auc of all dataset
    # g_pred = pred_adj.flatten()
    # g_real = test_adj.flatten()
    #
    # auc_score = roc_auc_score(g_real, g_pred)
    # print(f'auc_score: {auc_score}')
    # print(f'recall: {recall_score(g_real, g_pred)}')
    # print(f'accuracy: {accuracy_score(g_real, g_pred)}')
    # print(f'precision: {precision_score(g_real, g_pred)}')
    #
    # fpr, tpr, threshold = metrics.roc_curve(g_real, g_pred)
    # roc_auc = metrics.auc(fpr, tpr)
    # plt.figure(figsize=(6, 6))
    # plt.title('Validation ROC')
    # plt.plot(fpr, tpr, 'b', label='Val AUC = %0.3f' % roc_auc)
    # plt.legend(loc='lower right')
    # plt.plot([0, 1], [0, 1], 'r--')
    # plt.xlim([0, 1])
    # plt.ylim([0, 1])
    # plt.ylabel('True Positive Rate')
    # plt.xlabel('False Positive Rate')
    # plt.show()
    #
    # # ############################################################################# #
