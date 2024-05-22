import torch
import torch.nn as nn
import torch.nn.functional as F
from modules.graph_transformer import GraphTransformerLayer, MaskedGraphTransformerLayer

'''
This .py is used for designing a encoder-only  module.
Class Encoder is duplicated from RiFormer.py and is modified according to new ideas;
this sub-work is to test the utility of encoder only and redesign a lighter RI model based on graph transformer.
# ---------------------------------------------------- #
How to map attentions to exact a network structure?
1: ONLY PREDICTION ADJS
    a. original styles;(average)
    b. weighted addition;
    c.
2. BOTH ADJS AND DYNAMICS
    a. followed by a mlp/lstm;
    b. masked graph-transformer; 

'''


class Encoder(nn.Module):
    def __init__(self, num_nodes, in_dim, hid_dim, out_dim, num_heads, emb_type, num_layers, pred_steps, dropout=0.0,
                 tau=1.5,
                 residual=True):
        super(Encoder, self).__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.emb_type = emb_type
        self.num_layers = num_layers
        self.pred_steps = pred_steps
        self.dropout = dropout
        self.tau = tau
        self.residual = residual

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
        self.linear_1 = nn.Sequential(
            nn.Linear(self.num_nodes, self.num_nodes * 128, bias=True),
            nn.ReLU(),
            nn.Linear(self.num_nodes * 128, self.num_nodes, bias=True),
        )
        # self.linear_0 = nn.Sequential(
        #     nn.Linear(self.num_nodes, self.num_nodes * 2, bias=True),
        #     nn.ReLU(),
        #     nn.Linear(self.num_nodes * 2, self.num_nodes, bias=True),
        # )

        # PREDICTOR FOR ENCODER
        # self.predictor = EncPredictor_MLP(self.num_nodes, self.hid_dim, self.pred_steps)

    def forward(self, h):
        h = self.embedding_h(h)

        h, logits = self.transformer_layers[0](h)
        for transformer_layer in self.transformer_layers[1:]:
            h, logit = transformer_layer(h)
            logits = logits + logit
        logits = logits / self.num_layers

        logits = self.linear_1(logits) + logits
        # edges_0 = self.linear_0(logits) + logits
        # logits = torch.stack([edges_1, edges_0], dim=-1)

        # h = self.predictor(h, logits)
        return h, logits


'''
predict the future dynamics with the relations gotten from the previous dynamics;
here, we need to make use of the logits and the previous dynamics;
1.
'''


class EncPredictor_MLP(nn.Module):
    def __init__(self, num_nodes, in_dim, pred_steps, dropout=0.0, residual=True):
        super(EncPredictor_MLP, self).__init__()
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

    def forward(self, h, g):
        # 　prop on logit adj
        h = self.feature_propagation(g, h, prop_depth=2)
        # TODO: pe
        # 　h = h + self.scalling(pe(g))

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

    def feature_propagation(self, adj, features, prop_depth=2, alpha=0.1):
        features_prop = features.clone()
        for i in range(1, prop_depth + 1):
            # features_prop = torch.sparse.bmm(adj, features_prop)
            features_prop = torch.bmm(adj, features_prop)
            features_prop = (1 - alpha) * features_prop + alpha * features
        return features_prop
