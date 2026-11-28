# E2G2

E2G2 detects overlapping communities on attributed graphs. A shared two-layer multi-head graph convolution encodes a topological graph and a semantic hypergraph. Training then combines four objectives:


The joint objective is \(\alpha \mathcal{L}_{\mathrm{DGRD}}+\mathcal{L}_{\mathrm{SSM}}-\beta \mathcal{L}_{\mathrm{EMM}}\), plus L1 and L2 weight penalties.

## Layout

```
main.py                     training loop, fusion, GMM decoder, losses
hypergraph.py               attribute hypergraph co-occurrence matrix
methods/modules/improvgcn.py  shared M-GCN encoder
dataset/realnetwork.py      attributed-graph loader, label split, noise swaps
metrics/overlapping.py      overlapping NMI and micro-F1
metrics/disjoint.py         non-overlapping metrics
plot.py                     radar-chart helper
dataset/real networks/      graph files
```

## Requirements

The training entry point needs a CUDA device. `hypergraph.py` builds the attribute hypergraph on GPU.

- Python 3.7+
- PyTorch
- DGL
- NumPy
- SciPy
- scikit-learn
- NetworkX

`plot.py` also needs Matplotlib. If `fonts/TIMES.TTF` is present next to `plot.py`, plots use Times New Roman. `metrics/disjoint.py` imports the `community` package for non-overlapping modularity.

The checked run used Python 3.7, PyTorch 1.13.1 with CUDA 11.7, and DGL 0.9.1.

## Data

Each network is a pair of files in `dataset/real networks/`:

- `{name}.pkl`, a pickle dict with sparse `attr` (node attributes) and `label` (binary node-community matrix)
- `{name}_edges.dat`, an integer edge list with one `src dst` pair per line

`main.py` loads `fb_1684`. The same loader accepts any other pair that uses this layout.

## Run

From the repository root:

```bash
python main.py
```
