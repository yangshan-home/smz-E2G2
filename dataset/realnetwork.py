import dgl
import numpy as np
from dgl.data import DGLDataset
import pandas as pd
import random
import torch
import pickle as pkl
import warnings

warnings.filterwarnings('ignore')


class OverlappingRealNetwork(DGLDataset):
    def __init__(self, path="", path_edges="", name="", mask_shuffle=True, self_loop=True, mask_rate=[0.2, 0.6, 0.2],
                 p_mis=0., TR=0):
        # if not path.endswith("/"):
        #     path += "/"
        self.path = path
        self.path_edges = path_edges
        self.mask_shuffle = mask_shuffle
        self.self_loop = self_loop
        self.mask_rate = mask_rate
        self.p_mis = p_mis
        self.TR = TR
        # self.num_community = self.get_num_community(self.path + 'community.dat')
        assert sum(mask_rate) == 1
        super(OverlappingRealNetwork, self).__init__(name=name)

    def process(self):
        path = self.path
        path_edges = self.path_edges
        # features = np.loadtxt(fname=path + "features.dat", dtype=np.float32, delimiter='\t')
        # labels = np.loadtxt(path + 'community.dat')

        with open(path, 'rb') as f:
            data = pkl.load(f)  # data['...']
        labels = data['label'].toarray()
        features = data['attr'].toarray()
        edges = np.loadtxt(path_edges, dtype=np.int32)

        self.num_node = labels.shape[0]
        num_nodes = self.num_node
        self.num_community = labels.shape[1]

        mask_index = np.arange(start=0, stop=num_nodes)
        if self.mask_shuffle:
            np.random.shuffle(mask_index)

        train_mask = torch.BoolTensor(np.zeros(num_nodes))
        val_mask = torch.BoolTensor(np.zeros(num_nodes))
        test_mask = torch.BoolTensor(np.zeros(num_nodes))

        for i, v in enumerate(mask_index):
            if i < num_nodes * self.mask_rate[0]:
                train_mask[v] = True
            elif i < num_nodes * (self.mask_rate[0] + self.mask_rate[1]):
                # print("sss", num_nodes * self.mask_rate[0] + self.mask_rate[1])
                val_mask[v] = True
            else:
                test_mask[v] = True

        # Read the edge list.
        src = edges[:, 0]
        dest = edges[:, 1]

        # Swap the topology of randomly chosen nodes.
        num_topo = int(num_nodes * self.TR / 2)
        for i in range(num_topo):
            a = random.randint(0, num_nodes - 1)
            b = random.randint(0, num_nodes - 1)
            if a == b:
                continue
            else:
                indices_a_src = np.where(src == a)[0]
                indices_b_src = np.where(src == b)[0]
                indices_a_dest = np.where(dest == a)[0]
                indices_b_dest = np.where(dest == b)[0]
                for ii in indices_a_src:
                    src[ii] = b
                for iii in indices_a_dest:
                    dest[iii] = b
                for jj in indices_b_src:
                    src[jj] = a
                for jjj in indices_b_dest:
                    dest[jjj] = a

        # Swap attribute vectors of randomly chosen nodes.
        swap_count = int(num_nodes * self.p_mis / 2)
        for i in range(swap_count):
            a = random.randint(0, num_nodes - 1)
            b = random.randint(0, num_nodes - 1)
            # print(a, ' ', b)
            if a == b:
                continue
            features[[a, b], :] = features[[b, a], :]

        features = torch.FloatTensor(features)
        labels = torch.LongTensor(labels)

        self.graph = dgl.graph((src, dest), num_nodes=num_nodes)
        # if self.self_loop:
        #     self.graph = dgl.add_self_loop(self.graph)
        # print('number of edges:', self.graph.edges()[0].shape)
        # print('src:', src.shape)

        self.graph.ndata['feat'] = features
        self.graph.ndata['olp_label'] = labels
        self.graph.ndata['train_mask'] = train_mask
        self.graph.ndata['val_mask'] = val_mask
        self.graph.ndata['test_mask'] = test_mask
        # self.graph.ndata['num_classes'] = self.num_community

    def __len__(self):
        return 1

    def __getitem__(self, item):
        return self.graph

    @property
    def num_classes(self):
        return self.num_community




if __name__ == '__main__':
    # example_fb_1912()
    example_fb_1684()
    # example_mag_cs()
    # example_mag_eng()
