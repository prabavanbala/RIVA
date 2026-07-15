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
import wandb

from sklearn.metrics import roc_auc_score
import torch.nn.functional as F

from data.diffusion_amortized_dataset import DiffusionAmortizedDataset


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

        if epoch == 0 and batch_idx == 0:
            print("Graph 0 edges:", batch_relations[0].sum())
            print("Graph 50 edges:", batch_relations[50].sum())
            print("Graph difference:", torch.sum(torch.abs(batch_relations[0] - batch_relations[50])))
            print("input_dim =", args.input_dim)
            
        if args.dataset == "diffusion_amortized":
            # Average the observed trajectory
            #batch_feats = batch_feats.mean(dim=1)          # [B,N,1]
            #batch_feats = batch_feats[:, -1]
            #batch_feats = batch_feats[:, -1, :, :]
        
            # Predict the future trajectory
            batch_feats = batch_feats.squeeze(-1)      
            batch_feats = batch_feats.permute(0,2,1) #B,N,T
            batch_targets = batch_targets.squeeze(-1)     
            batch_targets = batch_targets.permute(0,2,1)
            
        optimizer.zero_grad()
        # model.forward()
        #print(batch_feats.shape)
        #output, prob, g_adj = model(batch_feats)
        output, prob, g_adj, logits = model(batch_feats)

        #if epoch in [0, 100, 200, 500] and batch_idx == 0:
        if epoch % 20 == 0 and batch_idx == 0:
            print("prob example:", prob[0,0,0]) #checking if kl learns N(N−1)log(K)
            print("class 0 mean:", prob[:,:,:,0].mean().item())
            print("class 1 mean:", prob[:,:,:,1].mean().item())
            #print("decoder adj mean:", g_adj.mean().item())
            #print("g_adj unique:", g_adj.unique())
            #print("g_adj mean:", g_adj.mean())
            print("true mean :", batch_relations.float().mean())
            print("mean prob class1 where true edge:", prob[:,:,:,1][batch_relations==1].mean().item())
            print("mean prob class1 where true non-edge:", prob[:,:,:,1][batch_relations==0].mean().item())
            #print("g_adj.mean(): ", g_adj.mean())

        if args.dataset == "diffusion_amortized":
            if epoch % 20 == 0 and batch_idx == 0:
            
                edge_prob = prob[:, :, :, 1]
                true_graph = batch_relations
            
                auc = roc_auc_score(
                    true_graph.flatten().cpu().numpy(),
                    edge_prob.flatten().detach().cpu().numpy()
                )
    
                print("Graph AUC:", auc)
    
                from sklearn.metrics import average_precision_score
    
                edge_prob = prob[:,:,:,1]
                true_graph = batch_relations
                
                ap = average_precision_score(
                    true_graph.flatten().cpu().numpy(),
                    edge_prob.flatten().detach().cpu().numpy()
                )
                
                print("Average precision:", ap)
        
        # output, g = model(batch_feats)

        #size test von Dimensionen
        if epoch == 0 and batch_idx == 0:
            #print("batch_feats shape :", batch_feats.shape)
            #print("output shape      :", output.shape)
            #print("batch target shape      :", batch_targets.shape)
            #print("batch_relations shape :", batch_relations.shape)
            #print("batch_relations.unique:", batch_relations.unique())
            #print("prob shape        :", prob.shape)
            #print("g_adj shape       :", g_adj.shape)
            #print("Configured variance:", args.variance)
            #print("Graph difference:", torch.sum(torch.abs(batch_relations[0]-batch_relations[50])))
            print("true graph mean:", batch_relations.float().mean().item())
            print("true graph unique:", torch.unique(batch_relations, return_counts=True))
            print("prob example:", prob[0,0,0])

        loss_nll = nll_gaussian(output,batch_targets, variance=args.variance)
        loss_kl = kl_categorical_uniform(prob, num_nodes=args.num_nodes)
        # loss_kl = kl_categorical_uniform(g_adj, num_nodes=args.num_nodes)
        #loss = loss_nll + loss_kl
        edge_prob = prob[:, :, :, 1]
        edge_logits = logits[:,:,:,1]

        # DEBUG: check graph prediction vs ground truth
        if epoch % 20 == 0 and batch_idx == 0:
            with torch.no_grad():
                print("edge probability: ", torch.sigmoid(edge_logits).mean().item())
                print("true edge rate: ", batch_relations.float().mean().item())
                print("logit mean: ", edge_logits.mean().item())
                print("logit std: ", edge_logits.std().item())
                print("edge mean: ", edge_logits[batch_relations == 1].mean().item())
                print("edge std :", edge_logits[batch_relations == 1].std().item())
                print("non-edge mean: ", edge_logits[batch_relations == 0].mean().item())
                print("non-edge std :", edge_logits[batch_relations == 0].std().item())
                print("gap:", ((edge_logits[batch_relations == 1].mean().item()) - (edge_logits[batch_relations == 0].mean().item())))
                #print("mean prob class1 where true edge:", prob[:,:,:,1][batch_relations==1].mean().item())
                #print("mean prob class1 where true non-edge:", prob[:,:,:,1][batch_relations==0].mean().item())

        pos_weight = (
            (batch_relations == 0).sum() /
            (batch_relations == 1).sum()
        )

        weight = torch.tensor([1.0, 68.5/31.5]).to(device)

        graph_loss = F.cross_entropy(
            logits.reshape(-1,2),
            batch_relations.reshape(-1).long(),
            weight=weight
        )
        
        '''graph_loss = F.binary_cross_entropy_with_logits(
            edge_logits,
            batch_relations.float(),
            pos_weight=pos_weight
        )'''

        #It tells network on average, predict about 31.5% edges.It doesn't force which edges (regulazier)
        '''graph_density = edge_prob.mean()
        target_density = 0.315
        density_loss = (graph_density - target_density).pow(2)'''

        #loss = loss_nll + loss_kl + 10.0 * graph_loss #because kl is comparatively huge we change this 
        #loss = loss_nll + 0.0001 * loss_kl + 10.0 * graph_loss
        #loss = 0.1 * loss_nll + 10.0 * graph_loss
        #loss = loss_nll + loss_kl + 50.0 * graph_loss
        loss = loss_nll + loss_kl + 10.0 * graph_loss
        #loss = (loss_nll + loss_kl + 10 * graph_loss + 5 * density_loss)
        #print("graph_loss:", graph_loss.item())
        #print("nll:", loss_nll.item())
        #print("kl:", loss_kl.item())
        #print("loss: ", loss.item())
        #print("edge_logits min/max:", edge_logits.min().item(), edge_logits.max().item())

        # backward and update optimizer
        loss.backward()

        #print('encoder.linear_1: ', model.encoder.linear_1)
        #print('encoder.linear_0: ', model.encoder.linear_0)

        '''for name, param in model.encoder.named_parameters():
            if param.grad is not None:
                print(name, param.grad.abs().mean().item())'''

        '''print(
            "encoder.linear_1.weight: ", model.encoder.linear_1.weight.grad.abs().mean().item()
        )
        
        print(
            "encoder.linear_0.weight: ", model.encoder.linear_0.weight.grad.abs().mean().item()
        )

        print(
            "WQ gradient: ", model.encoder.transformer_layers[0].attention.WQ.grad.abs().mean().item()
        )'''

        #print("WQ gradient:",model.encoder.transformer_layers[0].attention.WQ.grad.abs().mean())
        
        optimizer.step()

        epoch_loss += loss.item()
        epoch_kl += loss_kl.item()
        epoch_nll += loss_nll.item()

    epoch_loss /= len(train_loader)
    epoch_kl /= len(train_loader)
    epoch_nll /= len(train_loader)
    #print("len train_loader: ", len(train_loader))

    return optimizer, epoch_loss, epoch_train_acc, epoch_kl, epoch_nll


def evaluate_network(model, device, test_loader, epoch):
    model.eval()
    # model.eval()
    epoch_test_loss = 0
    epoch_test_acc = 0
    epoch_kl = 0
    epoch_nll = 0
    with (torch.no_grad()):
        for batch_idx, (batch_feats, batch_targets, batch_relations) in enumerate(test_loader):
            batch_feats, batch_targets, batch_relations = batch_feats.to(device), batch_targets.to(
                device), batch_relations.to(device)
            if args.dataset == "diffusion_amortized":
                # Average the observed trajectory
                #batch_feats = batch_feats.mean(dim=1)          # [B,N,1]
                #batch_feats = batch_feats[:, -1]
                #batch_feats = batch_feats[:, -1, :, :]
            
                # Predict the future trajectory
                batch_feats = batch_feats.squeeze(-1)      
                batch_feats = batch_feats.permute(0,2,1) #B,N,T
                batch_targets = batch_targets.squeeze(-1)     
                batch_targets = batch_targets.permute(0,2,1)
                    
            #print("VAL batch_feats:", batch_feats.shape)

            #if batch_feats.dim() == 4:
                #batch_feats = batch_feats[:, -1, :, :]
                #batch_targets = batch_targets[:, -1, :, :]
                #B, T, N, F = batch_feats.shape
                #batch_feats = batch_feats.reshape(B * T, N, F)
                #batch_feats = batch_feats[:, -1]
                #batch_targets = batch_targets[:, -1]

            output, prob, g_adj, logits = model(batch_feats)

            loss_nll = nll_gaussian(output, batch_targets, variance=args.variance)
            loss_kl = kl_categorical_uniform(prob, num_nodes=args.num_nodes)
            #loss = loss_nll + loss_kl
            edge_prob = prob[:, :, :, 1]

            #edge_logits = logits[:, :, :, 1]

            '''pos_weight = (
                (batch_relations == 0).sum() /
                (batch_relations == 1).sum()
            )
            
            graph_loss = F.binary_cross_entropy_with_logits(
                edge_logits,
                batch_relations.float(),
                pos_weight=pos_weight
            )'''
            weight = torch.tensor([1.0, 68.5 / 31.5], device=device)

            graph_loss = F.cross_entropy(
                logits.reshape(-1, 2),
                batch_relations.reshape(-1).long(),
                weight=weight
            )

            #It tells network on average, predict about 31.5% edges.It doesn't force which edges (regulazier)
            '''graph_density = edge_prob.mean()
            target_density = 0.315
            density_loss = (graph_density - target_density).pow(2)'''
            
            loss = loss_nll + loss_kl + 10.0 * graph_loss
            #loss = (loss_nll + loss_kl + 10 * graph_loss + 5 * density_loss)
            #loss = loss_nll + 0.0001 * loss_kl + 10.0 * graph_loss
            #loss = loss_nll + loss_kl + 50.0 * graph_loss
            #loss = 0.1 * loss_nll + 10.0 * graph_loss
            #print("Graph Loss: ", graph_loss.item())

            epoch_test_loss += loss.item()
            epoch_kl += loss_kl.item()
            epoch_nll += loss_nll.item()

        epoch_test_loss /= len(test_loader)
        epoch_kl /= len(test_loader)
        epoch_nll /= len(test_loader)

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
    config.add_argument('--cfg', dest='cfg', type=str, default='cfg_default',
                        help='name of parameter configs.')
    args = arg_parse(config.parse_args().cfg)

    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_SENTRY"] = "false"

    # Initialize Weights & Biases
    wandb.init(
        project="thesis",
        group="RIVA",              # Change to your project name
        name=f"{args.dataset}_{args.model_name}",
        config=vars(args)
    )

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
    elif args.dataset in ['kuramoto5']:
        train_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='train', field=args.field, dim=args.dim, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        val_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='valid', field=args.field, dim=args.dim, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
        test_loader = DataLoader(
            SimDataset2D(dataset=args.dataset, flag='test', field=args.field, dim=args.dim, lable_length=args.pred_steps),
            batch_size=args.batch_size, shuffle=False, generator=torch.Generator(device='cuda:0'))
    elif args.dataset == 'diffusion_amortized':
        data_path = args.data_path
        '''def make_loader(flag):
            return DataLoader(
                DiffusionAmortizedDataset(
                    data_path,
                    flag=flag,
                    input_length=args.input_length,
                    label_length=args.pred_steps
                ),
                batch_size=args.batch_size,
                shuffle=False,
                generator=torch.Generator(device='cuda:0')
            )

        print("dataset x shape:", dataset.x.shape)
        print("dataset length:", len(dataset))
    
        train_loader = make_loader('train')
        val_loader = make_loader('valid')
        test_loader = make_loader('test')'''
        train_dataset = DiffusionAmortizedDataset(
            data_path,
            flag='train',
            input_length=args.input_length,
            label_length=args.pred_steps
        )
    
        valid_dataset = DiffusionAmortizedDataset(
            data_path,
            flag='valid',
            input_length=args.input_length,
            label_length=args.pred_steps
        )
    
        test_dataset = DiffusionAmortizedDataset(
            data_path,
            flag='test',
            input_length=args.input_length,
            label_length=args.pred_steps
        )
    
        print("train x shape:", train_dataset.x.shape)
        print("train y shape:", train_dataset.y.shape)
        print("train graphs shape:", train_dataset.graphs.shape)
        print("train dataset length:", len(train_dataset))
    
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            generator=torch.Generator(device='cuda:0')
        )
    
        val_loader = DataLoader(
            valid_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            generator=torch.Generator(device='cuda:0')
        )
    
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            generator=torch.Generator(device='cuda:0')
        )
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

    #wandb
    wandb.watch(model, log="all", log_freq=100)
    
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
    per_epoch_time = []
    best_train_loss = 9.9e7
    best_train_epoch = 0
    best_val_loss = 9.9e7
    best_val_epoch = 0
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
                epoch_val_loss, epoch_val_acc = evaluate_network(model, device, val_loader, epoch)

                epoch_train_losses.append(epoch_train_loss)
                epoch_val_losses.append(epoch_val_loss)
                epoch_train_accs.append(epoch_train_acc)
                epoch_val_accs.append(epoch_val_acc)
                epoch_train_kls.append(epoch_train_kl)
                epoch_train_nlls.append(epoch_train_nll)

                writer.add_scalar('train/_loss', epoch_train_loss, epoch)
                writer.add_scalar('val/_loss', epoch_val_loss, epoch)
                writer.add_scalar('train/_kl', epoch_train_kl, epoch)
                writer.add_scalar('train/_nll', epoch_train_nll, epoch)
                # writer.add_scalar('test/_acc', epoch_test_acc, epoch)
                writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch)

                wandb.log({
                    "epoch": epoch,
                    "train/loss": epoch_train_loss,
                    "val/loss": epoch_val_loss,
                    "train/kl": epoch_train_kl,
                    "train/nll": epoch_train_nll,
                    "learning_rate": optimizer.param_groups[0]["lr"]
                })

                t.set_postfix({'time': '%.2f' % (time.time() - start),
                               'lr': '%.4e' % optimizer.param_groups[0]['lr'],
                               'train_loss': '%.4f' % epoch_train_loss,
                               'val_loss': '%.4f' % epoch_val_loss,
                               'train_kl': '%.4f' % epoch_train_kl,
                               'train_nll': '%.4f' % epoch_train_nll}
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
                    if file.split('_')[-1][0] == 'l' or file.split('_')[-1][0] == 'a':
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
    wandb.finish()
