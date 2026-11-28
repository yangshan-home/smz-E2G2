import os
import torch
import torch.nn.functional as F
from scipy import sparse
from methods.modules.improvgcn import ImprovGCN
import dgl
from dataset.realnetwork import OverlappingRealNetwork
from sklearn.metrics.pairwise import cosine_similarity
import time
from metrics.overlapping import overlapping_nmi, overlapping_f1_score, find_best_thresh
import numpy as np
import torch.nn as nn
from hypergraph import get_hypergraph_gpu

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def knn_graph(feat, topk, weight=False, loop=True):
    feat = feat.cpu().numpy()
    sim_feat = cosine_similarity(feat)
    sim_matrix = np.zeros(shape=(feat.shape[0], feat.shape[0]))

    inds = []
    for i in range(sim_feat.shape[0]):
        ind = np.argpartition(sim_feat[i, :], -(topk + 1))[-(topk + 1):]
        inds.append(ind)
    for i, vs in enumerate(inds):
        for v in vs:
            if v == i:
                pass
            else:
                if weight is True:
                    sim_matrix[i][v] = sim_feat[i][v]
                    sim_matrix[v][i] = sim_feat[v][i]
                else:
                    sim_matrix[i][v] = 1
                    sim_matrix[v][i] = 1

    sp_matrix = sparse.csr_matrix(sim_matrix)
    dgl_matrix = dgl.from_scipy(sp_matrix)
    if loop is True:
        dgl_matrix = dgl.add_self_loop(dgl_matrix)
    return dgl_matrix


def hyper_graph(sim_matrix, loop=True):
    sp_matrix = sparse.csr_matrix(sim_matrix)
    dgl_matrix = dgl.from_scipy(sp_matrix)
    if loop is True:
        dgl_matrix = dgl.add_self_loop(dgl_matrix)
    return dgl_matrix


class Attention(nn.Module):
    def __init__(self, emb_dim, hidden_size=16):
        super(Attention, self).__init__()
        self.project = nn.Sequential(
            nn.Linear(emb_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1, bias=False)
        )

    def forward(self, z):
        w = self.project(z)
        beta = torch.softmax(w, dim=1)
        temp = (beta * z).sum(1)
        return temp


class InteractiveAttention(nn.Module):
    """Cross-channel expansion, bilinear scores, then self-attention fusion."""

    def __init__(self, emb_dim):
        super().__init__()
        self.W = nn.Parameter(torch.empty(emb_dim, emb_dim))
        nn.init.xavier_uniform_(self.W)
        self.attn = nn.MultiheadAttention(emb_dim, num_heads=1, dropout=0.0, batch_first=True)

    def get_weights(self):
        return [w for n, w in self.named_parameters() if 'bias' not in n]

    def forward(self, h_t, h_s):
        # H'_T = [H_T, H_S], H'_S = [H_S, H_T]
        h_t_exp = torch.stack([h_t, h_s], dim=1)
        h_s_exp = torch.stack([h_s, h_t], dim=1)

        s1 = (torch.matmul(h_t_exp, self.W) * h_s_exp).sum(dim=-1)
        s2 = (torch.matmul(h_s_exp, self.W) * h_t_exp).sum(dim=-1)
        w1 = torch.softmax(s1, dim=1)
        w2 = torch.softmax(s2, dim=1)

        mix1 = (w1.unsqueeze(-1) * h_t_exp).sum(dim=1)
        mix2 = (w2.unsqueeze(-1) * h_s_exp).sum(dim=1)
        tokens = torch.stack([mix1, mix2], dim=1)
        fused, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        return fused.mean(dim=1)


class GaussianMixtureHypergraphDecoder(nn.Module):
    """Semantic hypergraph reconstruction: Sigmoid(H_TS C Z)."""

    def __init__(self, n_comm, n_feat, latent_dim=64):
        super().__init__()
        n_anchor = n_comm
        self.mu = nn.Parameter(torch.empty(n_comm, latent_dim))
        self.log_sigma2 = nn.Parameter(torch.zeros(n_comm))
        self.anchors = nn.Parameter(torch.empty(n_anchor, latent_dim))
        self.semantic = nn.Parameter(torch.empty(n_anchor, n_feat))
        nn.init.xavier_uniform_(self.mu)
        nn.init.xavier_uniform_(self.anchors)
        nn.init.xavier_uniform_(self.semantic)

    def get_weights(self):
        return [w for n, w in self.named_parameters() if 'bias' not in n]

    def community_gaussian(self):
        diff = self.anchors.unsqueeze(0) - self.mu.unsqueeze(1)
        dist2 = diff.pow(2).sum(dim=-1)
        sigma2 = self.log_sigma2.exp().clamp(min=1e-4, max=1e4).unsqueeze(1)
        log_prob = -0.5 * dist2 / sigma2
        return torch.softmax(log_prob, dim=1)

    def forward(self, h_ts):
        c = self.community_gaussian()
        return torch.sigmoid(h_ts @ c @ self.semantic)


def semi_grad_function(z1, z2, tau):
    # Element-wise exponential used by the contrastive scores.
    f = lambda x: torch.exp(x / tau)
    # L2-normalize node embeddings.
    norm_z1 = F.normalize(z1, dim=1)
    norm_z2 = F.normalize(z2, dim=1)
    # Similarity between the two augmented views and within each view.
    sim_t = norm_z1 @ norm_z2.T
    sim1 = f(sim_t)
    sim2 = f(norm_z1 @ norm_z1.T)
    sim3 = f(norm_z2 @ norm_z2.T)

    # Sum of negative-pair similarities.
    neg_sum1 = sim1.sum(dim=1)
    neg_sum2 = sim2.sum(dim=1)
    neg_sum3 = sim3.sum(dim=1)
    # Positive pairs lie on the diagonal of the cross-view similarity.
    sim_diag = sim1.diag()
    l1 = -torch.log(sim_diag / ((neg_sum1 + neg_sum2) + sim_diag))
    l2 = -torch.log(sim_diag / ((neg_sum1 + neg_sum3) + sim_diag))
    l = ((l1 + l2) / 2).mean()
    return l


class SMODGCN:
    def __init__(self, graph, num_class, lr=5e-4, normalize_feature=False, lamda=0.5, alpha=1e-8, beta=1e-6):
        """

        :param graph: dgl.DGLGraph
        :param num_class: number of communities
        :param lr: learning rate
        :param normalize_feature: whether to normalize input features
        :param lamda: retained for call compatibility; the semi-supervised term uses coefficient 1
        """
        self.graph = graph
        self.hyper_adj_matrix = get_hypergraph_gpu(self.graph.ndata['feat'])
        self.adj = graph.adjacency_matrix().to_dense().float()
        self.num_class = num_class
        self.lr = lr
        self.normalize_feature = normalize_feature
        self.lamda = lamda
        self.alpha = alpha
        self.beta = beta
        self.B = self.compute_B_matrix()

    def compute_B_matrix(self):
        # B_ij = A_ij - d_i d_j / (2m), 2m = sum_i d_i
        deg = self.adj.sum(dim=1, keepdim=True)
        two_m = deg.sum().clamp(min=1.0)
        return self.adj - deg.matmul(deg.t()) / two_m

    def semi_supervised_loss(self, h_t, labels, train_mask):
        y = labels[train_mask].float()
        h = h_t[train_mask].clamp(min=1e-8)
        denom = y.sum(dim=1, keepdim=True)
        valid = denom.squeeze(1) > 0
        y = y[valid]
        h = h[valid]
        if y.numel() == 0:
            return h_t.new_zeros(())
        y = y / y.sum(dim=1, keepdim=True)
        return -(y * torch.log(h)).sum()

    def emm_objective(self, h_t):
        # D_ii = sum_c H_ic^2 + eps
        eps = 1e-8
        membership = (h_t * h_t).sum(dim=1) + eps
        dh = h_t * membership.unsqueeze(1)
        modularity = self.B.to(h_t.device)
        return torch.trace(dh.transpose(0, 1) @ modularity @ dh)

    def l2_reg_loss(self, model, scale=1e-4):
        """Get L2 loss for model weights."""
        loss = 0.0
        for w in model.get_weights():
            loss = loss + w.pow(2.).sum()
        return loss * scale

    def l1_reg_loss(self, model, scale=1e-4):
        loss = 0.
        for w in model.get_weights():
            loss = loss + w.abs().sum()
        return loss * scale

    def train(self, max_epoch, eq_modul, re_topo, re_attr, unsupervised=False):
        torch.manual_seed(2025)
        np.random.seed(0)
        torch.cuda.manual_seed_all(2025)

        torch.autograd.set_detect_anomaly(True)

        features = self.graph.ndata['feat'].to(device)
        in_feat = features.shape[1]
        n_hidden = 64
        num_class = self.num_class

        gcn = ImprovGCN(in_feat, n_hidden, num_class, 0.).to(device)
        self.atten = InteractiveAttention(num_class).to(device)
        self.gmm = GaussianMixtureHypergraphDecoder(num_class, in_feat, latent_dim=n_hidden).to(device)
        params = list(gcn.parameters())
        if re_attr:
            params += list(self.atten.parameters()) + list(self.gmm.parameters())
        optimizer = torch.optim.Adam(params, lr=self.lr)
        labels = self.graph.ndata['olp_label'].to(device)
        train_mask = self.graph.ndata['train_mask'].to(device)
        test_mask = self.graph.ndata['test_mask'].to(device)

        nmi_results = []
        f1_score_results = []
        u_max = []

        # KNN graph of the attribute hypergraph. k = 10.
        kgraph1 = knn_graph(self.graph.ndata['feat'], 10).to(device)
        kgraph = knn_graph(self.hyper_adj_matrix, 10).to(device)
        for e in range(1, max_epoch + 1):
            gcn.train()
            self.atten.train()
            self.gmm.train()
            # Shared M-GCN on the topological graph and the semantic hypergraph.
            u_topo = gcn(self.graph.to(device), features)
            u_attr = gcn(kgraph, features)
            u_ts = self.atten(u_topo, u_attr) if re_attr else None

            # Semi-supervised loss: row-normalized multi-label NLL on H_T.
            loss = features.new_zeros(())
            if not unsupervised:
                loss = loss + self.semi_supervised_loss(u_topo, labels, train_mask)

            # Dual reconstruction. The semantic term is sum (I_S - Sigmoid(H_TS C Z))^2.
            loss_dgrd = features.new_zeros(())
            use_dgrd = False
            if re_topo:
                adj = self.adj.to(device)
                prob_edge = torch.sigmoid(u_topo.matmul(u_topo.t())).clamp(1e-8, 1 - 1e-8)
                nll = (adj * torch.log(prob_edge) + (1 - adj) * torch.log(1 - prob_edge)).sum()
                loss_dgrd = loss_dgrd - nll / (adj.size(0) ** 2)
                use_dgrd = True
            if re_attr:
                incidence_hat = self.gmm(u_ts)
                loss_dgrd = loss_dgrd + (features - incidence_hat).pow(2).sum()
                use_dgrd = True
            if use_dgrd:
                loss = loss + self.alpha * loss_dgrd

            # Extended modularity maximization.
            if eq_modul:
                loss = loss - self.beta * self.emm_objective(u_topo)

            loss = loss + self.l2_reg_loss(gcn, 1e-5)
            loss = loss + self.l1_reg_loss(gcn, 1e-6)
            if re_attr:
                loss = loss + self.l2_reg_loss(self.atten, 1e-5)
                loss = loss + self.l1_reg_loss(self.atten, 1e-6)
                loss = loss + self.l2_reg_loss(self.gmm, 1e-5)
                loss = loss + self.l1_reg_loss(self.gmm, 1e-6)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if e % 1 == 0:
                gcn.eval()
                thresh = 3.0 / num_class
                nmi = overlapping_nmi(labels[test_mask].cpu().numpy(), u_topo[test_mask].detach().cpu().numpy(), thresh)
                f1_score = overlapping_f1_score(labels[test_mask].cpu().numpy(),
                                                u_topo[test_mask].detach().cpu().numpy(), thresh)
                nmi_results.append(nmi)
                f1_score_results.append(f1_score)
                u_max.append(u_topo[test_mask].detach().cpu().numpy())

            if e % max_epoch == 0:
                print('*' * 100)
                print("loss:", loss)
                print('Epoch {}: max overlapping NMI {:.4f}'.format(e, np.max(nmi_results)))
                print('Epoch {}: max overlapping NMI at epoch {}'.format(e, np.argmax(nmi_results) + 1))
                print('Epoch {}: max overlapping F1 {:.4f}'.format(e, np.max(f1_score_results)))
                print('Epoch {}: max overlapping F1 at epoch {}'.format(e, np.argmax(f1_score_results) + 1))
        return np.max(nmi_results), np.max(f1_score_results)


def example_fb_1684():
    time_start = time.time()
    dataset_name = 'fb_1684'
    prior_rate = 0.02
    attr_mis = 0
    topo_mis = 0
    re_topo, re_attr, eq_modul = True, True, True
    for i in range(1):
        ds = OverlappingRealNetwork(
            path=os.path.join(BASE_DIR, "dataset", "real networks", f"{dataset_name}.pkl"),
            path_edges=os.path.join(BASE_DIR, "dataset", "real networks", f"{dataset_name}_edges.dat"),
            name="fb_1684",
                                    mask_rate=[prior_rate, 0.0, 1-prior_rate], p_mis=attr_mis, TR=topo_mis)
        graph = ds[0]
        print(
            f"Run {i + 1}: dataset={dataset_name}, prior={prior_rate * 100:.1f}%, "
            f"attribute noise={attr_mis}, edge noise={topo_mis}, "
            f"topology reconstruction={re_topo}, attribute reconstruction={re_attr}, EMM={eq_modul}"
        )
        model = SMODGCN(graph, num_class=ds.num_classes, lr=0.01, lamda=0.5, alpha=1e-9,
                        beta=1e-6)  # alpha -9   beta -6
        onmi_avg_list, f1_avg_list = model.train(max_epoch=600, eq_modul=eq_modul, re_topo=re_topo, re_attr=re_attr)
        # print(f"Mean ONMI: {round(sum(onmi_avg_list) / len(onmi_avg_list), 4)}, "
        #       f"mean F1: {round(sum(f1_avg_list) / len(f1_avg_list), 4)}")
        time_end = time.time()
        elapsed = time_end - time_start
        print('Training time: {} min {:.2f} sec'.format(int(elapsed // 60), elapsed % 60))


if __name__ == '__main__':
    example_fb_1684()
    # example_fb_1912()
    # example_mag_eng()
    # example_mag_cs()
    # example_mag_chem()
