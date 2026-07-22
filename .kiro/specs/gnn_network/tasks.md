# GNN Network — Implementation Tasks

## Task 1 — Synthetic Graph Builder
**File:** `gnn.py`  
**Function:** `make_graph() -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]`

- [ ] Create 34 nodes split evenly into 2 communities (17 each)
- [ ] Assign node labels: community 0 → label 0, community 1 → label 1
- [ ] Generate node feature matrix `x` of shape `(34, 10)` using `torch.randn`
- [ ] Build edge list: dense intra-community edges + ~10 random inter-community edges
- [ ] Convert edge list to COO `edge_index` tensor of shape `(2, E)` dtype `torch.long`
- [ ] Create train/val/test boolean masks with 60/20/20 split using `torch.randperm`
- [ ] Return `x, edge_index, y, train_mask, val_mask, test_mask`

---

## Task 2 — Manual GCNConv Layer
**File:** `gnn.py`  
**Class:** `GCNConv(nn.Module)`

- [ ] Accept constructor args: `in_channels: int`, `out_channels: int`
- [ ] Define a learnable weight matrix `W` of shape `(in_channels, out_channels)` using `nn.Linear(in_channels, out_channels, bias=False)`
- [ ] In `forward(x, edge_index)`:
  - [ ] Add self-loops to `edge_index` (append `[0..N-1, 0..N-1]`)
  - [ ] Compute degree vector `deg` from the augmented edge index
  - [ ] Compute `D^{-1/2}` normalization per node
  - [ ] Apply symmetric normalization: `norm[i] * norm[j]` per edge
  - [ ] Aggregate messages: use `torch.zeros` output buffer + `scatter_add` over source nodes
  - [ ] Apply linear transform `W` to aggregated features
  - [ ] Return updated node embeddings

---

## Task 3 — GNN Model
**File:** `gnn.py`  
**Class:** `GNN(nn.Module)`

- [ ] Constructor args: `in_channels`, `hidden_channels`, `out_channels`
- [ ] Instantiate `self.conv1 = GCNConv(in_channels, hidden_channels)`
- [ ] Instantiate `self.conv2 = GCNConv(hidden_channels, out_channels)`
- [ ] In `forward(x, edge_index)`:
  - [ ] Pass through `conv1` → ReLU → Dropout(p=0.5, training=self.training)
  - [ ] Pass through `conv2`
  - [ ] Return raw logits (no softmax — `CrossEntropyLoss` handles it)

---

## Task 4 — Device Setup
**File:** `gnn.py`

- [ ] Detect accelerator with `torch.accelerator.is_available()` (mirrors `neural_netrok.py` style)
- [ ] Move `x`, `edge_index`, `y`, masks, and `model` to the selected device

---

## Task 5 — Training Loop
**File:** `gnn.py`

- [ ] Instantiate `GNN(in_channels=10, hidden_channels=16, out_channels=2)`
- [ ] Use `Adam` optimizer with `lr=0.01`, `weight_decay=5e-4`
- [ ] Run for 200 epochs
- [ ] Each epoch: zero grad → forward → `cross_entropy` on `train_mask` nodes → backward → step
- [ ] Every 10 epochs print: `Epoch {e:03d} | Loss: {loss:.4f} | Val Acc: {acc:.4f}`

---

## Task 6 — Evaluation
**File:** `gnn.py`

- [ ] Switch model to `eval()` mode
- [ ] Run forward pass with `torch.no_grad()`
- [ ] Compute `pred = logits.argmax(dim=1)`
- [ ] Compute test accuracy over `test_mask` nodes
- [ ] Print `Test Accuracy: {acc:.4f}`

---

## Acceptance Criteria

| Criterion | Expected |
|---|---|
| Script runs without errors | ✓ |
| Final test accuracy | ≥ 0.70 (synthetic data is separable) |
| No external downloads | ✓ |
| No `torch_geometric` import | ✓ |
| Prints loss every 10 epochs | ✓ |
