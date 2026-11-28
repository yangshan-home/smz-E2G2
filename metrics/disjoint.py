# -*- coding: utf-8 -*-
from sklearn.metrics import normalized_mutual_info_score
from sklearn.metrics import f1_score as F1
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment
import numpy as np
import networkx as nx
import community
import warnings


def nmi(label: np.array, pred: np.array):
    """
    Non-overlapping normalized mutual information.

    :param label: ground-truth community labels
    :param pred: predicted community labels
    """
    return normalized_mutual_info_score(label, pred)


def ac(label: np.array, pred: np.array):
    """
    Non-overlapping clustering accuracy after optimal label matching.

    :param label: ground-truth community labels
    :param pred: predicted community labels
    """
    labels = label.astype(np.int64)
    assert pred.size == labels.size
    D = max(pred.max(), labels.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(pred.size):
        w[pred[i], labels[i]] += 1

    ind = linear_sum_assignment(w.max() - w)
    ind = np.array(ind).T
    return sum([w[i, j] for i, j in ind]) * 1.0 / pred.size


def ari(label: np.array, pred: np.array):
    """
    Non-overlapping adjusted Rand index.

    :param label: ground-truth community labels
    :param pred: predicted community labels
    """
    return adjusted_rand_score(label, pred)


def modularity(adj: np.array, pred: np.array):
    """
    Non-overlapping modularity.

    :param adj: adjacency matrix
    :param pred: predicted community labels
    """
    graph = nx.from_numpy_matrix(adj.numpy())
    part = pred.tolist()
    index = range(0, len(part))
    dic = zip(index, part)
    part = dict(dic)
    modur = community.modularity(part, graph)
    return modur


def f1_score():
    return NotImplementedError
