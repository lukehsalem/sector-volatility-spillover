"""Spatio-temporal GNN over a time-varying directed spillover graph.

Shapes: x (B, L, N, F), A (B, L, N, N) with A[b, t, i, j] = weight of edge j -> i.
Diagonal of A is ignored (self-information goes through W_self), so the graph=none ablation
(identity A) reduces exactly to a node-wise GRU with shared weights.
"""
import torch
import torch.nn as nn


class GraphConv(nn.Module):
    """h_i' = W_self h_i + W_nb * sum_j A_ij h_j  (j != i)."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.self_lin = nn.Linear(d_in, d_out)
        self.nb_lin = nn.Linear(d_in, d_out, bias=False)

    def forward(self, h, A):  # h (..., N, d), A (..., N, N)
        A = A - torch.diag_embed(torch.diagonal(A, dim1=-2, dim2=-1))
        return self.self_lin(h) + self.nb_lin(A @ h)


class STGNN(nn.Module):
    def __init__(self, n_nodes, n_feat, d=32, dropout=0.1):
        super().__init__()
        self.inp = GraphConv(n_feat, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.out_gc = GraphConv(d, d)
        self.head = nn.Linear(d, 1)
        self.node_bias = nn.Parameter(torch.zeros(n_nodes))
        self.drop = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x, A):
        B, L, N, _ = x.shape
        h = self.drop(self.act(self.inp(x, A)))                  # (B, L, N, d) spatial per step
        h = h.permute(0, 2, 1, 3).reshape(B * N, L, -1)           # node-wise sequences
        _, hT = self.gru(h)                                       # (1, B*N, d) temporal
        hT = hT.squeeze(0).reshape(B, N, -1)
        z = self.drop(self.act(self.out_gc(hT, A[:, -1])))        # spatial on latest graph
        return self.head(z).squeeze(-1) + self.node_bias          # (B, N) standardized log rv_{t+1}
