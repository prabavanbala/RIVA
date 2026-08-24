import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
import math

"""
    Single Attention Head
"""


class SingleHeadAttentionLayer(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim):
        super(SingleHeadAttentionLayer, self).__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.WQ = nn.Parameter(torch.randn(self.in_dim, self.out_dim), requires_grad=True)
        self.bias_Q = nn.Parameter(torch.randn(self.out_dim), requires_grad=True)
        self.WK = nn.Parameter(torch.randn(self.in_dim, self.out_dim), requires_grad=True)
        self.bias_K = nn.Parameter(torch.randn(self.out_dim), requires_grad=True)
        self.WV = nn.Parameter(torch.randn(self.in_dim, self.out_dim), requires_grad=True)
        self.bias_V = nn.Parameter(torch.randn(self.out_dim), requires_grad=True)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.WQ, mode='fan_out', a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.WK, mode='fan_out', a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.WV, mode='fan_out', a=math.sqrt(5))
        stdv = 1. / math.sqrt(self.self.out_dim)
        self.bias_Q.data.uniform_(-stdv, stdv)
        self.bias_K.data.uniform_(-stdv, stdv)
        self.bias_V.data.uniform_(-stdv, stdv)

    def forward(self, h):
        Q_h = torch.matmul(h, self.WQ) + self.bias_Q
        K_h = torch.matmul(h, self.WK) + self.bias_K
        V_h = torch.matmul(h, self.WV) + self.bias_V

        relations = torch.matmul(Q_h, K_h.transpose(1, 2)) / np.sqrt(self.out_dim)
        # att = F.softmax(relations, dim=1)
        att = torch.matmul(relations, V_h)

        return att, relations  # relations=Q*K^T/sqrt(d_k)


class MultiHeadAttentionLayer(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, num_heads):
        super(MultiHeadAttentionLayer, self).__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_heads = num_heads

        self.WQ = nn.Parameter(torch.randn(self.in_dim, self.out_dim * self.num_heads), requires_grad=True)
        self.bias_Q = nn.Parameter(torch.randn(self.out_dim * self.num_heads), requires_grad=True)
        self.WK = nn.Parameter(torch.randn(self.in_dim, self.out_dim * self.num_heads), requires_grad=True)
        self.bias_K = nn.Parameter(torch.randn(self.out_dim * self.num_heads), requires_grad=True)
        self.WV = nn.Parameter(torch.randn(self.in_dim, self.out_dim * self.num_heads), requires_grad=True)
        self.bias_V = nn.Parameter(torch.randn(self.out_dim * self.num_heads), requires_grad=True)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.WQ, mode='fan_out', a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.WK, mode='fan_out', a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.WV, mode='fan_out', a=math.sqrt(5))
        stdv = 1. / math.sqrt(self.out_dim)
        self.bias_Q.data.uniform_(-stdv, stdv)
        self.bias_K.data.uniform_(-stdv, stdv)
        self.bias_V.data.uniform_(-stdv, stdv)

    def forward(self, h):
        Q_h = torch.matmul(h, self.WQ) + self.bias_Q
        K_h = torch.matmul(h, self.WK) + self.bias_K
        V_h = torch.matmul(h, self.WV) + self.bias_V

        # input dim: [batch_size, num_nodes, in_dim]
        relations = torch.bmm(Q_h, K_h.transpose(1, 2)) / np.sqrt(self.out_dim)

        sym = (relations - relations.transpose(1,2)).abs().mean()

        #print("sym in MultiHeadAttentionLayer.forward(): ", sym.item())

        # does it need to add softmax?
        # att = F.softmax(relations, dim=-1)  # should be changed

        #att = torch.matmul(relations, V_h)
        att_weights = F.softmax(relations, dim=-1)
        att = torch.matmul(att_weights, V_h)

        return att, relations  # relations=Q*K^T/sqrt(d_k)


'''
Key point: QK'=QK .* adj(g), which only preserves related attentions between nodes who have edges!!!!!!
'''


class MaskedMultiHeadAttentionLayer(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, num_heads):
        super(MaskedMultiHeadAttentionLayer, self).__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_heads = num_heads

        self.WQ = nn.Parameter(torch.randn(self.in_dim, self.out_dim * self.num_heads), requires_grad=True)
        self.bias_Q = nn.Parameter(torch.randn(self.out_dim * self.num_heads), requires_grad=True)
        self.WK = nn.Parameter(torch.randn(self.in_dim, self.out_dim * self.num_heads), requires_grad=True)
        self.bias_K = nn.Parameter(torch.randn(self.out_dim * self.num_heads), requires_grad=True)
        self.WV = nn.Parameter(torch.randn(self.in_dim, self.out_dim * self.num_heads), requires_grad=True)
        self.bias_V = nn.Parameter(torch.randn(self.out_dim * self.num_heads), requires_grad=True)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.WQ, mode='fan_out', a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.WK, mode='fan_out', a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.WV, mode='fan_out', a=math.sqrt(5))
        stdv = 1. / math.sqrt(self.out_dim)
        self.bias_Q.data.uniform_(-stdv, stdv)
        self.bias_K.data.uniform_(-stdv, stdv)
        self.bias_V.data.uniform_(-stdv, stdv)

    def forward(self, h, g):
        Q_h = torch.matmul(h, self.WQ) + self.bias_Q
        K_h = torch.matmul(h, self.WK) + self.bias_K
        V_h = torch.matmul(h, self.WV) + self.bias_V

        QK = torch.matmul(Q_h, K_h.transpose(1, 2)) / np.sqrt(self.out_dim)
        Masked_QK = torch.mul(QK, g)  # QK .* adj

        # output = F.softmax(Masked_QK, dim=1)
        output = torch.matmul(Masked_QK, V_h)

        return output, Masked_QK  # output also only includes partial information


"""
    Graph Transformer Layer

"""


class GraphTransformerLayer(nn.Module):

    def __init__(self, num_nodes, in_dim, out_dim, num_heads, dropout=0.0, residual=True):
        super(GraphTransformerLayer, self).__init__()

        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.num_heads = num_heads
        self.dropout = dropout
        self.residual = residual

        # self.attentions = nn.ModuleList([
        #     SingleHeadAttentionLayer(self.num_nodes, self.in_dim, self.out_dim) for _ in range(self.num_heads)])
        self.attention = MultiHeadAttentionLayer(self.num_nodes, self.in_dim, self.out_dim, self.num_heads)

        self.O = nn.Linear(self.out_dim * self.num_heads, self.out_dim)
        # self.O = nn.Linear(self.out_dim, self.out_dim)
        # while input with shape [N,C,L], this parameter should be C
        # self.batch_norm1 = nn.BatchNorm1d(self.num_nodes)
        self.batch_norm1 = nn.LayerNorm(self.out_dim)
        # FFN
        self.FFN_layer1 = nn.Linear(self.out_dim, self.out_dim * 2)
        self.FFN_layer2 = nn.Linear(self.out_dim * 2, self.out_dim)
        # self.batch_norm2 = nn.BatchNorm1d(self.num_nodes)
        self.batch_norm2 = nn.LayerNorm(self.out_dim)

    def forward(self, h):
        h_res1 = h  # for first residual connection, shape as self.hid_dim

        h, relations = self.attention(h)

        #debug
        '''print(
            "relations in GraphTransformerLayer.forward():",
            relations.mean().item(),
            relations.std().item(),
            relations.min().item(),
            relations.max().item()
        )'''
        #
        
        h = self.O(h)   # Scaling process

        if self.residual:
            h = h_res1 + h  # residual connection
        h = self.batch_norm1(h)

        h_res2 = h  # for second residual connection
        # FFN
        h = F.relu(self.FFN_layer1(h))
        if self.dropout > 0:
            h = F.dropout(h, self.dropout, training=self.training)
        h = F.relu(self.FFN_layer2(h))
        if self.dropout > 0:
            h = F.dropout(h, self.dropout, training=self.training)

        if self.residual:
            h = h_res2 + h  # residual connection
        h = self.batch_norm2(h)

        return h, relations  # relations=Q*K^T/sqrt(d_k)

    # need to rewrite
    # def __repr__(self):
    #     return '{}(in_channels={}, out_channels={}, heads={}, residual={})'.format(self.__class__.__name__,
    #                                                                                self.in_channels,
    #                                                                                self.out_channels, self.num_heads,
    #
    #                                                                                self.residual)


'''
This MaskedGraphTransformerLayer only for decoder, which could support network structure(g) inferred by encoder.

For now, this MaskedGraphTransformerLayer could more focus on local structure information!
'''


class MaskedGraphTransformerLayer(nn.Module):

    def __init__(self, num_nodes, in_dim, out_dim, num_heads, dropout=0.0, residual=True):
        super(MaskedGraphTransformerLayer, self).__init__()

        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.num_heads = num_heads
        self.dropout = dropout
        self.residual = residual

        # self.attentions = nn.ModuleList([
        # SingleHeadAttentionLayer(self.num_nodes, self.in_dim, self.out_dim) for _ in range(self.num_heads)])
        self.attention = MaskedMultiHeadAttentionLayer(self.num_nodes, self.in_dim, self.out_dim, self.num_heads)

        self.O = nn.Linear(self.out_dim * self.num_heads, self.out_dim)
        # self.O = nn.Linear(self.out_dim, self.out_dim)

        # self.batch_norm1 = nn.BatchNorm1d(self.num_nodes)
        self.batch_norm1 = nn.LayerNorm(self.out_dim)
        # FFN
        self.FFN_layer1 = nn.Linear(self.out_dim, self.out_dim * 2)
        self.FFN_layer2 = nn.Linear(self.out_dim * 2, self.out_dim)

        # self.batch_norm2 = nn.BatchNorm1d(self.num_nodes)
        self.batch_norm2 = nn.LayerNorm(self.out_dim)

    def forward(self, h, g):

        h_res1 = h  # for first residual connection, shape as self.hid_dim

        # Forward for GraphTransformer Layers
        # h1, relations = self.attentions[0](h)
        # for attention in self.attentions[1:]:
        #     att, relation = attention(h)
        #     h1 = torch.cat([h1, att], dim=1)
        #     relations = relations + relation
        # relations = relations / self.num_heads

        h, masked_relations = self.attention(h, g)
        h = self.O(h)

        if self.residual:
            h = h_res1 + h  # residual connection
        h = self.batch_norm1(h)

        h_res2 = h  # for second residual connection
        # FFN
        h = self.FFN_layer1(h)
        h = F.relu(h)
        if self.dropout > 0:
            h = F.dropout(h, self.dropout, training=self.training)

        h = self.FFN_layer2(h)
        h = F.relu(h)
        if self.dropout > 0:
            h = F.dropout(h, self.dropout, training=self.training)

        if self.residual:
            h = h_res2 + h  # residual connection
        h = self.batch_norm2(h)

        return h, masked_relations  # relations=Q*K^T/sqrt(d_k)


if __name__ == '__main__':
    # for test
    # model = GraphTransformerLayer(5, 32, 32, 8, 0.0, residual=True)
    # input = torch.randn(5, 32)
    # # input_emb = torch.matmul(input, torch.randn(8, 32))
    # output, logits = model(input)
    # print(output.shape)
    # print(logits)
    # print('TEST DONE!')

    # new test for adding batch_size dimension
    model = GraphTransformerLayer(5, 32, 32, 8, 0.0, residual=True)
    input = torch.randn(8, 5, 32)
    output, logits = model(input)
    print(output.shape)
    print(logits)
