# -*- coding: utf-8 -*-
import pickle as pkl
import numpy as np
import torch


def get_hypergraph_gpu(attrs):
    n, e = attrs.shape
    attrs_gpu = torch.FloatTensor(attrs).cuda()

    # Node set of each attribute hyperedge.
    nodes = [torch.nonzero(attrs_gpu[:, j]).squeeze(1) for j in range(e)]
    A = torch.zeros(n, n).cuda()

    for edge_nodes in nodes:
        # Pairwise co-occurrence inside one hyperedge.
        combinations = torch.combinations(edge_nodes, with_replacement=False)
        unique_combinations, counts = torch.unique(combinations, dim=0, return_counts=True)
        # Update the co-occurrence adjacency.
        A[unique_combinations[:, 0], unique_combinations[:, 1]] = A[unique_combinations[:, 0], unique_combinations[:, 1]] + counts
        A[unique_combinations[:, 1], unique_combinations[:, 0]] = A[unique_combinations[:, 1], unique_combinations[:, 0]] + counts
    # row_sums = A.sum(dim=1)
    # A_row_normalized = A / (row_sums.unsqueeze(1) + 1)
    return A


