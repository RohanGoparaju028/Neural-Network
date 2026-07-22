# GNN Network — Design

## Architecture Overview

```
Raw Graph Data (nodes + edges)
        │
        ▼
  Node Feature Matrix X  ──────────────────────────────────┐
  Edge Index (2 x E)                                        │
        │                                                   │
        ▼                                                   │
  GCNConv Layer 1  (in_features → 16)                      │
        │  ReLU + Dropout                                   │
        ▼                                                   │
  GCNConv Layer 2  (16 → num_classes)                      │
        │                                                   │
        ▼                                                   │
  Log-Softmax → CrossEntropyLoss ◄──── Ground Truth Labels─┘
        │
        ▼
  Predicted Class per Node
```

## Components

### 1. Synthetic Graph Data (`make_graph`)

We build a simple two-community (two-class) graph:

| Property         | Value                          |
|------------------|-------------------------------|
| Nodes            | 34 (Karate-club-like structure)|
| Node features    | 10-dim random float vector     |
| Classes          | 2 (community 0 and community 1)|
| Edges            | Random intra-community + a few inter-community edges |
| Splits           | 60 % train / 20 % val / 20 % test (random masks) |

The graph is stored as plain `torch.Tensor` objects:
- `x`  — shape `(N, 10)` float32 node features
- `edge_index` — shape `(2, E)` long, COO format
- `y`  — shape `(N,)` long node labels
- `train_mask`, `val_mask`, `test_mask` — bool tensors of shape `(N,)`

No `torch_geometric.data.Data` wrapper is required; tensors are passed directly to the model.

### 2. GCN Layer (manual implementation)

To avoid requiring `torch_geometric` as a hard dependency, the GCN message-passing step is implemented manually:

```
H' = D^{-1/2} A_hat D^{-1/2} H W
```

where `A_hat = A + I` (self-loops added). This is encapsulated in a custom `GCNConv` `nn.Module` that accepts `(x, edge_index)` and returns updated node embeddings.

### 3. Model — `GNN(nn.Module)`

```python
class GNN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        # layer 1: GCNConv(in_channels → hidden_channels)
        # layer 2: GCNConv(hidden_channels → out_channels)

    def forward(self, x, edge_index):
        x = relu(self.conv1(x, edge_index))
        x = dropout(x, training=self.training)
        x = self.conv2(x, edge_index)
        return x          # raw logits, shape (N, num_classes)
```

### 4. Training Loop

```
for epoch in 1..epochs:
    model.train()
    optimizer.zero_grad()
    out = model(x, edge_index)          # (N, C) logits
    loss = cross_entropy(out[train_mask], y[train_mask])
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        val_acc = accuracy(out[val_mask], y[val_mask])
        print(epoch, loss, val_acc)
```

### 5. Evaluation

```
model.eval()
with torch.no_grad():
    out = model(x, edge_index)
    pred = out.argmax(dim=1)
    test_acc = (pred[test_mask] == y[test_mask]).float().mean()
print(f"Test Accuracy: {test_acc:.4f}")
```

## File Layout

```
simple_neural_network/
├── neural_netrok.py          # existing MLP (unchanged)
├── gnn.py                    # new GNN implementation
└── .kiro/
    └── specs/
        └── gnn_network/
            ├── requirements.md
            ├── design.md
            └── tasks.md
```

## Dependencies

| Library    | Already in project? | Notes                        |
|------------|---------------------|------------------------------|
| torch      | Yes                 | Core tensor ops + autograd   |
| torchvision| Yes                 | Not needed for GNN           |

No new dependencies are required. The GCN layer is hand-rolled using sparse matrix operations available in core PyTorch.
