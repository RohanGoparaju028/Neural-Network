import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Device setup (mirrors neural_netrok.py style) ────────────────────────────
if torch.accelerator.is_available():
    device = torch.accelerator.current_accelerator().type
else:
    device = "cpu"
print(f"Using {device} device")

torch.manual_seed(42)


# ── Task 1: Synthetic graph builder ──────────────────────────────────────────
def make_graph():
    """
    Build a simple 2-community graph with 34 nodes (17 per community).

    Returns
    -------
    x          : (34, 10)  float32 node features
    edge_index : (2,  E)   long    COO edge list
    y          : (34,)     long    node labels  (0 or 1)
    train_mask : (34,)     bool
    val_mask   : (34,)     bool
    test_mask  : (34,)     bool
    """
    num_nodes = 34
    num_per_community = 17
    num_features = 10

    # Node features: community 0 centered at +1, community 1 at -1
    # so the two classes are linearly separable in feature space
    x0 = torch.randn(num_per_community, num_features) + 1.0
    x1 = torch.randn(num_per_community, num_features) - 1.0
    x = torch.cat([x0, x1], dim=0)  # (34, 10)

    # Labels
    y = torch.cat([
        torch.zeros(num_per_community, dtype=torch.long),
        torch.ones(num_per_community, dtype=torch.long),
    ])

    # Edges — dense intra-community connections
    edges = []
    for start in [0, num_per_community]:
        for i in range(start, start + num_per_community):
            for j in range(i + 1, start + num_per_community):
                edges.append([i, j])
                edges.append([j, i])

    # A few inter-community edges (add noise / realism)
    inter = [
        [0, 17], [1, 18], [2, 19], [3, 20],
        [4, 21], [5, 22], [6, 23], [7, 24],
        [8, 25], [9, 26],
    ]
    for u, v in inter:
        edges.append([u, v])
        edges.append([v, u])

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()  # (2, E)

    # Train / val / test masks — 60 / 20 / 20
    perm = torch.randperm(num_nodes)
    n_train = int(0.6 * num_nodes)
    n_val   = int(0.2 * num_nodes)

    train_idx = perm[:n_train]
    val_idx   = perm[n_train:n_train + n_val]
    test_idx  = perm[n_train + n_val:]

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask   = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask  = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx]     = True
    test_mask[test_idx]   = True

    return x, edge_index, y, train_mask, val_mask, test_mask


# ── Task 2: Manual GCNConv layer ─────────────────────────────────────────────
class GCNConv(nn.Module):
    """
    Graph Convolutional layer — hand-rolled, no torch_geometric required.

    Implements:  H' = D^{-1/2} A_hat D^{-1/2} H W
    where A_hat = A + I  (self-loops added inside forward).
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels, bias=False)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)

        # Add self-loops: append [0..N-1] → [0..N-1]
        self_loops = torch.arange(num_nodes, device=x.device).unsqueeze(0).repeat(2, 1)
        edge_index_aug = torch.cat([edge_index, self_loops], dim=1)  # (2, E+N)

        src, dst = edge_index_aug[0], edge_index_aug[1]

        # Degree of each node in the augmented graph
        deg = torch.zeros(num_nodes, device=x.device).scatter_add(
            0, dst, torch.ones(dst.size(0), device=x.device)
        )

        # D^{-1/2} normalization
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0

        # Per-edge normalization coefficient: norm[src] * norm[dst]
        norm = deg_inv_sqrt[src] * deg_inv_sqrt[dst]  # (E+N,)

        # Aggregate: out[dst] += norm * x[src]
        # Expand norm for broadcasting over feature dim
        agg = torch.zeros(num_nodes, x.size(1), device=x.device)
        agg.scatter_add_(
            0,
            dst.unsqueeze(1).expand(-1, x.size(1)),
            norm.unsqueeze(1) * x[src],
        )

        return self.linear(agg)


# ── Task 3: GNN model ─────────────────────────────────────────────────────────
class GNN(nn.Module):
    """Two-layer Graph Convolutional Network for node classification."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x  # raw logits — CrossEntropyLoss handles softmax


# ── Task 4: Move data and model to device ────────────────────────────────────
x, edge_index, y, train_mask, val_mask, test_mask = make_graph()

x          = x.to(device)
edge_index = edge_index.to(device)
y          = y.to(device)
train_mask = train_mask.to(device)
val_mask   = val_mask.to(device)
test_mask  = test_mask.to(device)

model = GNN(in_channels=10, hidden_channels=16, out_channels=2).to(device)
print(model)
print(f"\nGraph  | nodes: {x.size(0)}  edges: {edge_index.size(1)}  features: {x.size(1)}")
print(f"Splits | train: {train_mask.sum().item()}  val: {val_mask.sum().item()}  test: {test_mask.sum().item()}\n")


# ── Task 5: Training loop ─────────────────────────────────────────────────────
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

def train_epoch():
    model.train()
    optimizer.zero_grad()
    out  = model(x, edge_index)
    loss = F.cross_entropy(out[train_mask], y[train_mask])
    loss.backward()
    optimizer.step()
    return loss.item(), out

def accuracy(logits, mask, labels):
    pred = logits.argmax(dim=1)
    return (pred[mask] == labels[mask]).float().mean().item()

print("Training...")
for epoch in range(1, 201):
    loss, out = train_epoch()
    if epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            out_eval = model(x, edge_index)
        val_acc = accuracy(out_eval, val_mask, y)
        print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Val Acc: {val_acc:.4f}")
        model.train()


# ── Task 6: Evaluation ────────────────────────────────────────────────────────
model.eval()
with torch.no_grad():
    logits = model(x, edge_index)

test_acc = accuracy(logits, test_mask, y)
print(f"\nTest Accuracy: {test_acc:.4f}")
