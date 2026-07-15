import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from modules.graph_transformer import GraphTransformerLayer, MaskedGraphTransformerLayer
from utils.utils import get_laplacian_PE


class Encoder(nn.Module):
    def __init__(self, num_nodes, in_dim, hid_dim, out_dim, num_heads, emb_type, num_layers, dropout=0.0, tau=1.5,
                 residual=True):
        super(Encoder, self).__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.emb_type = emb_type
        self.num_layers = num_layers
        self.dropout = dropout
        self.tau = tau
        self.residual = residual

        #print("Encoder emb_type =", self.emb_type)
        #print("type of emb_type", type(self.emb_type), self.emb_type)

        if self.emb_type == 1:
            self.embedding_h = nn.Linear(self.in_dim, self.hid_dim, bias=True)
        else:
            self.embedding_h = nn.Sequential(
                nn.Linear(self.in_dim, self.hid_dim, bias=True),
                nn.ReLU(),
                nn.Linear(self.hid_dim, self.hid_dim * 2, bias=True),
                nn.ReLU(),
                nn.Linear(self.hid_dim * 2, self.hid_dim, bias=True)
            )

        self.transformer_layers = nn.ModuleList(
            [GraphTransformerLayer(self.num_nodes, self.hid_dim, self.out_dim, self.num_heads, dropout=self.dropout,
                                   residual=self.residual) for _ in range(self.num_layers)])

        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * self.hid_dim, self.hid_dim),
            nn.ReLU(),
            nn.Linear(self.hid_dim, 1)
        )
        
        '''self.linear_1 = nn.Sequential(
            nn.Linear(self.num_nodes, self.num_nodes * 2, bias=True),
            nn.ReLU(),
            nn.Linear(self.num_nodes * 2, self.num_nodes, bias=True),
        )
        self.linear_0 = nn.Sequential(
            nn.Linear(self.num_nodes, self.num_nodes * 2, bias=True),
            nn.ReLU(),
            nn.Linear(self.num_nodes * 2, self.num_nodes, bias=True),
        )'''
        '''self.edge_predictor = nn.Sequential(
        nn.Linear(self.hid_dim, self.hid_dim),
        nn.ReLU(),
        nn.Linear(self.hid_dim, 1)
        )'''

    def forward(self, h):
        h = self.embedding_h(h)
        #print("encoder input:", h.shape)
        # h, logits = self.transformer_layers[0](h)
        '''for transformer_layer in self.transformer_layers:
            h, logit = transformer_layer(h)
            # logits = logits + logit'''
        logits_sum = 0

        for transformer_layer in self.transformer_layers:
            h, logit = transformer_layer(h)
            logits_sum = logits_sum + logit
        
        logit = logits_sum / len(self.transformer_layers)
        # logits = logits / self.num_layers  # get the average of all logits computed by GraphTransformerLayers

        #edges_1 = self.linear_1(logit) + logit
        #edges_0 = self.linear_0(logit) + logit
        #logits = torch.stack([edges_1, edges_0], dim=-1)

        #these 3 lines commented out to try something new for better prediction
        #edges_1 = self.linear_1(logit)
        #edges_0 = self.linear_0(logit)
        #logits = torch.stack([edges_1, edges_0], dim=-1)

        #print('edges_1.mean(): ', edges_1.mean())
        #print('edges_0.mean(): ', edges_0.mean())
        
        #print('edges_1-edges_0: ', (edges_1-edges_0).abs().mean())

        #edge_logits = self.edge_predictor(logit).squeeze(-1)

        # make two-class logits for Gumbel softmax
        '''logits = torch.stack(
            [
                -edge_logits,   # class 0: no edge
                edge_logits     # class 1: edge
            ],
            dim=-1
        )
        
        return h, logits, edge_logits'''
        hi = h.unsqueeze(2).expand(-1, -1, self.num_nodes, -1)
        hj = h.unsqueeze(1).expand(-1, self.num_nodes, -1, -1)
        
        pair = torch.cat([hi, hj], dim=-1)
        
        edge_logits = self.edge_mlp(pair).squeeze(-1)
        
        logits = torch.stack(
            [
                -edge_logits,
                edge_logits
            ],
            dim=-1
        )

        return h, logits


class Decoder(nn.Module):
    def __init__(self, num_nodes, in_dim, hid_dim, out_dim, num_heads, num_layers, pred_steps, dropout, residual=True,
                 PE=True, extra_prop=True, prop_depth=1, alpha=0.1, predictor_type='MLP'):
        super(Decoder, self).__init__()

        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.pred_steps = pred_steps

        self.dropout = dropout
        self.residual = residual
        self.PE = PE
        self.extra_prop = extra_prop
        self.prop_depth = prop_depth
        self.alpha = alpha

        self.predictor_type = predictor_type
        assert (self.predictor_type == 'MLP')

        if self.PE:
            self.pe_embedding = nn.Linear(self.num_nodes, self.hid_dim, bias=True)

        self.transformer_layers = nn.ModuleList(
            [MaskedGraphTransformerLayer(self.num_nodes, self.hid_dim, self.hid_dim, self.num_heads,
                                         dropout=self.dropout,
                                         residual=self.residual) for _ in range(self.num_layers)])
        if self.predictor_type == 'MLP':
            self.predictor_mlp = Predictor_MLP(self.num_nodes, self.hid_dim, self.pred_steps, dropout=self.dropout,
                                               residual=self.residual)
        if self.predictor_type == 'LSTM':
            self.predictor_lstm = Predictor_LSTM(self.num_nodes, self.hid_dim, self.pred_steps, dropout=self.dropout,
                                                 residual=self.residual)
        if self.predictor_type == 'Single_MLP':
            self.single_predictor_mlp = SingleStepPredictor_MLP(self.num_nodes, self.hid_dim, self.pred_steps,
                                                                dropout=self.dropout,
                                                                residual=self.residual)

    def forward(self, h, g):

        if self.PE:
            g1 = g.clone().cpu()
            np_g = g1.detach().numpy()
            # Add batch processing to this step
            # (_, PE) = get_laplacian_PE(np_g)
            PE = torch.tensor(np.array([get_laplacian_PE(np_g[i, ...]) for i in range(np_g.shape[0])]),
                              dtype=torch.float32)
            PE = PE.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
            emb_PE = self.pe_embedding(PE)
            h = h + emb_PE
        h_res = h

        # long range propagation on g
        if self.extra_prop:
            h = self.feature_propagation(g, h, prop_depth=self.prop_depth, alpha=self.alpha)
        # masked attention transformer layer based g
        for transformer_layer in self.transformer_layers:
            h, _ = transformer_layer(h, g)
        h = h + h_res

        if self.predictor_type == 'MLP':
            output = self.predictor_mlp(h)
        if self.predictor_type == 'LSTM':
            output = self.predictor_lstm(h)
        if self.predictor_type == 'Single_MLP':
            output = self.single_predictor_mlp(h)
        return output

    # feature long-range propagation
    def feature_propagation(self, adj, features, prop_depth=2, alpha=0.1):
        # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # features = features.to(device)
        # adj = adj.to(device)
        features_prop = features.clone()
        for i in range(1, prop_depth + 1):
            # features_prop = torch.sparse.bmm(adj, features_prop)
            features_prop = torch.bmm(adj, features_prop)
            features_prop = (1 - alpha) * features_prop + alpha * features
        return features_prop


class Predictor_MLP(nn.Module):
    def __init__(self, num_nodes, in_dim, pred_steps, dropout=0.0, residual=True):
        super(Predictor_MLP, self).__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.pred_steps = pred_steps

        self.dropout = dropout
        self.residual = residual

        self.out_fc1 = nn.Linear(self.in_dim, 2 * self.in_dim, bias=True)
        self.bn1 = nn.LayerNorm(2 * self.in_dim)
        self.out_fc2 = nn.Linear(2 * self.in_dim, self.in_dim, bias=True)
        self.bn2 = nn.LayerNorm(self.in_dim)
        self.out_fc3 = nn.Linear(self.in_dim, self.pred_steps, bias=True)

        self.init_weights()

    def forward(self, h):
        h_res = h
        h = self.bn1(F.relu(self.out_fc1(h)))
        h = self.bn2(F.relu(self.out_fc2(h)))

        if self.residual:
            h += h_res
        return self.out_fc3(h)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight.data)
                m.bias.data.fill_(0.1)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


class SingleStepPredictor_MLP(nn.Module):
    def __init__(self, num_nodes, in_dim, pred_steps=1, dropout=0.0, residual=True):
        super(SingleStepPredictor_MLP, self).__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.pred_steps = pred_steps
        assert (self.pred_steps == 1)
        self.dropout = dropout
        self.residual = residual

        self.out_fc1 = nn.Linear(self.in_dim, 2 * self.in_dim, bias=True)
        self.bn1 = nn.BatchNorm1d(self.num_nodes)
        self.out_fc2 = nn.Linear(2 * self.in_dim, self.in_dim, bias=True)
        self.bn2 = nn.BatchNorm1d(self.num_nodes)
        self.out_fc3 = nn.Linear(self.in_dim, self.pred_steps, bias=True)  # pred_steps always =1

        self.init_weights()

    def forward(self, h):
        h_res = h
        h = self.bn1(F.relu(self.out_fc1(h)))
        h = self.bn2(F.relu(self.out_fc2(h)))

        if self.residual:
            h += h_res
        return self.out_fc3(h)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight.data)
                m.bias.data.fill_(0.1)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


class Predictor_LSTM(nn.Module):
    def __init__(self, num_nodes, in_dim, pred_steps, dropout, residual=True):
        super(Predictor_LSTM, self).__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.pred_steps = pred_steps  # not used

        self.dropout = dropout
        self.residual = residual

        # self.lstm = nn.LSTM(input_size=self.in_dim, hidden_size=self.in_dim * 2, num_layers=3, bias=True,
        #                     batch_first=True)
        # self.linear = nn.Linear(self.in_dim * 2, pred_steps, bias=True)

        self.lstm = nn.LSTM(input_size=self.num_nodes, hidden_size=self.in_dim * 2, num_layers=3, bias=True,
                            batch_first=True)
        self.linear = nn.Linear(self.in_dim * 2, self.in_dim, bias=True)

    def forward(self, h):
        h = torch.transpose(h, 1, 2)

        # pred_steps = 1
        # h, (_, _) = self.lstm(h)
        # h = self.linear(h)
        # output = h[:, -1, :]

        # pred_steps >1
        assert (h.shape[1] <= self.pred_steps)
        for i in range(self.pred_steps):
            h = h[:, i:, :]
            h = self.lstm(h)
            h = self.linear(h)
            output = h[:, -1, :]
            h = torch.cat([h, output], dim=1)
        output = h[:, -self.pred_steps:, :]
        output = torch.transpose(output, 1, 2)
        return output


class RIVA(nn.Module):
    def __init__(self, num_nodes, in_dim, hid_dim, out_dim, pred_steps, num_heads, enc_emb_type,
                 enc_num_layers, tau, dec_num_layers, dropout=0.0, residual=True, PE=True, prop=True,
                 predictor_type='MLP'):
        super(RIVA, self).__init__()
        # self.batch_size = batch_size
        self.num_nodes = num_nodes
        self.in_dim = in_dim  # dim of input features
        self.hid_dim = hid_dim  # input -> embedding(input)
        self.out_dim = out_dim
        self.pred_steps = pred_steps

        self.num_heads = num_heads
        self.enc_emb_type = enc_emb_type
        self.enc_num_layers = enc_num_layers
        self.tau = tau
        self.dec_num_layers = dec_num_layers
        self.dropout = dropout
        self.residual = residual
        self.PE = PE
        self.prop = prop
        self.predictor_type = predictor_type
        self.encoder = Encoder(self.num_nodes, self.in_dim, self.hid_dim, self.out_dim, self.num_heads,
                               self.enc_emb_type, self.enc_num_layers, self.dropout, self.tau,
                               residual=self.residual)  # hid_dim = out_dim in enc

        self.decoder = Decoder(self.num_nodes, self.hid_dim, self.hid_dim, self.out_dim, self.num_heads,
                               self.dec_num_layers, pred_steps=self.pred_steps, dropout=self.dropout,
                               residual=self.residual, PE=self.PE, extra_prop=self.prop,
                               predictor_type=self.predictor_type)

    '''def forward(self, h):
        # encoder
        h, logits = self.encoder(h)
        # get the logtis and then sample a network structure

        # in training, hard = false; in eval, hard = true -> (now, deprecated)
        # g_adj = gumbel_softmax(logits, dim=-1, tau=0.5, hard=True, eps=1e-10)  # hard = not self.training
        # Modified to torch.nn.gumbel_softmax()
        # utils.gumbel_softmax deprecated

        # g_adj = F.gumbel_softmax(logits, dim=-1, tau=self.tau, hard=True, eps=1e-10)
        g_adj = F.gumbel_softmax(logits, dim=-1, tau=self.tau, hard=not self.training, eps=1e-10)

        # variable branch rewrite
        # add param tau to softmax of prob
        prob = F.softmax(logits / self.tau, dim=-1)

        # ############################################################### #
        # ==================Partial variables structure ================= #
        #  enc output:   logits  ([num_nodes,num_nodes,2])                #
        #               /      \                                          #
        #           softmax  gumbel-softmax                               #
        #              |        |                                         #
        #             prob  edges(g_adj)                                  #
        #              |        |                                         #
        #           KL_loss    dec -> output                              #
        # ############################################################### #
        assert (prob.shape[-1] == 2)
        adj = g_adj[..., 0]
        output = self.decoder(h, adj)
        return output, prob, adj'''
    
    def forward(self, h):

        h, logits = self.encoder(h)
    
        '''if not self.training:
            pass
    
        if torch.rand(1).item() < 0.001:
            print("logits mean:", logits.mean().item())
            print("logits std:", logits.std().item())
            print("logits sample:", logits[0,0,0])'''
    
        g_adj = F.gumbel_softmax(
            logits,
            dim=-1,
            tau=self.tau,
            hard=not self.training,
            #eps=1e-10
        )
        #print("encoder logits:", logits[0,0,0])
        #print("encoder logits mean:", logits.mean().item())
        #print("encoder logits std:", logits.std().item())
    
        prob = F.softmax(logits / self.tau, dim=-1)

        #print("after softmax:", prob[0,0,0])
        #print("tau:", self.tau)
    
        adj = g_adj[...,1]
        output = self.decoder(h, adj)
    
        return output, prob, adj, logits


class RIVA_heter(nn.Module):
    def __init__(self, num_nodes, in_dim, hid_dim, out_dim, pred_steps, num_heads, enc_emb_type,
                 enc_num_layers, tau, dec_num_layers, dropout=0.0, residual=True, PE=True, prop=True,
                 predictor_type='MLP', task='one-hot'):
        super(RIVA_heter, self).__init__()
        # self.batch_size = batch_size
        self.num_nodes = num_nodes
        self.in_dim = in_dim  # dim of input features
        self.hid_dim = hid_dim  # input -> embedding(input)
        self.out_dim = out_dim
        self.pred_steps = pred_steps

        self.num_heads = num_heads
        self.enc_emb_type = enc_emb_type
        self.enc_num_layers = enc_num_layers
        self.tau = tau
        self.dec_num_layers = dec_num_layers
        self.dropout = dropout
        self.residual = residual
        self.PE = PE
        self.prop = prop
        self.predictor_type = predictor_type
        self.task = task

        self.encoder = Encoder(self.num_nodes, self.in_dim, self.hid_dim, self.out_dim, self.num_heads,
                               self.enc_emb_type, self.enc_num_layers, self.dropout, self.tau,
                               residual=self.residual)  # hid_dim = out_dim in enc
        self.decoder = Decoder(self.num_nodes, self.hid_dim, self.hid_dim, self.out_dim, self.num_heads,
                               self.dec_num_layers, pred_steps=self.pred_steps, dropout=self.dropout,
                               residual=self.residual, PE=self.PE, extra_prop=self.prop,
                               predictor_type=self.predictor_type)

    def forward(self, h):
        h, logits = self.encoder(h)

        g_adj = F.gumbel_softmax(logits, dim=-1, tau=self.tau, hard=False, eps=1e-10)

        prob = F.softmax(logits / self.tau, dim=-1)

        assert (prob.shape[-1] == 2)
        adj = g_adj[..., 0]
        output = self.decoder(h, adj)
        return output, prob, adj


if __name__ == '__main__':
    pass
