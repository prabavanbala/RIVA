import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
import math
#import time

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
        #assert Q_h.dim() == 3
        #assert K_h.dim() == 3

        # does it need to add softmax?
        # att = F.softmax(relations, dim=-1)  # should be changed

        # input dim: [batch_size, num_nodes, in_dim] #we comm this block out and try something new to improve AUC (diff)
        #relations = torch.bmm(Q_h, K_h.transpose(1, 2)) / np.sqrt(self.out_dim) #1
        #att = torch.matmul(relations, V_h) #2
        #return att, relations  # relations=Q*K^T/sqrt(d_k) #3

        #relations = torch.bmm(Q_h, K_h.transpose(1, 2)) / np.sqrt(self.out_dim)

        #if torch.rand(1).item() < 0.001: #debug start
            #print('relations.mean(): ', relations.mean())
            #print('relations.std(): ', relations.std())
        
            #edge_mask = batch_relations.bool()
        
            #print('relations[edge_mask].mean(); ', relations[edge_mask].mean())
            #print('relations[~edge_mask].mean(): ', relations[~edge_mask].mean()) #debug end

        #att = torch.matmul(relations, V_h)
        
        #graph_relations = relations.clone()

        scores = torch.bmm(Q_h, K_h.transpose(1, 2))
        scores = scores / math.sqrt(self.out_dim)
        
        att = F.softmax(scores, dim=-1)
        
        output = torch.bmm(att, V_h)
        
        return output, scores
        
        #return att, relations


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

        #Masked_QK = torch.mul(QK, g)  # QK .* adj #1/2

        #output = F.softmax(Masked_QK, dim=1)
        #output = torch.matmul(Masked_QK, V_h) #2/2

        #attention_scores = QK.masked_fill(g == 0, mask_value)
        #t0 = time.time()
        QK = torch.bmm(Q_h, K_h.transpose(1, 2)) / math.sqrt(self.out_dim)
        #print("QK:", time.time()-t0)

        mask_value = -1e9
        
        #attention_scores = QK.masked_fill(g < 0.5, mask_value)

        #we mask this to avoid -1e9 or Nan
        self_mask = torch.eye(g.size(1), device=g.device)
        g = g + self_mask.unsqueeze(0)
        #print('QK.shape: ', QK.shape)
        #print('g.shape: ',g.shape)
        #print('QK.type: ',QK.dtype)
        #print('g.type: ',g.dtype)
        
        attention_scores = QK.masked_fill(g < 0.5, -1e9)
        #attention_scores = QK + torch.log(g + 1e-8)
        #threshold = max(0.1, 0.5 * (1 - epoch / 100))
        #attention_scores = QK.masked_fill(g < threshold, -1e9)

        #attention_scores = QK + torch.log(prob[...,1] + 1e-8)
        #attention_weights = F.softmax(attention_scores, dim=-1)

        '''if epoch < 50:
            # soft graph guidance
            attention_scores = QK + torch.log(g + 1e-8)
        
        else:
            # gradually enforce graph structure
            threshold = max(0.1, 0.5 * (1 - epoch / 100))
        
            attention_scores = QK.masked_fill(
                g < threshold,
                -1e9
            )'''
        
        attention_weights = F.softmax(attention_scores, dim=-1)


        #attention_weights = F.softmax(QK, dim=-1)
        #attention_weights = attention_weights * g
        #attention_weights = attention_weights / (
        #    attention_weights.sum(dim=-1, keepdim=True) + 1e-8
        #)

        #t0 = time.time()
        output = torch.bmm(attention_weights, V_h)
        #print("bmm:", time.time()-t0)

        #return output, Masked_QK  # output also only includes partial information
        return output, attention_weights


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
        #assert h.dim() == 3, f"GraphTransformer expects [B,N,F], got {h.shape}"
        #print("h shape into attention:", h.shape)
        h_res1 = h  # for first residual connection, shape as self.hid_dim

        h, relations = self.attention(h)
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
