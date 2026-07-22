# GNN Network — Requirements

## Overview
Build a Graph Neural Network (GNN) using PyTorch that performs node classification on a simple synthetic graph dataset. The goal is to demonstrate the core GNN workflow: constructing graph data, building a multi-layer GNN model, training it, and evaluating accuracy.

## Requirements

### R1 — Graph Data
- The network must operate on graph-structured data where nodes have feature vectors and edges define relationships between nodes.
- Data must be constructed programmatically (no external download required) so the script is self-contained and runnable offline.
- Each node must have a label used for supervised node classification.

### R2 — Model Architecture
- The model must use at least two Graph Convolutional layers (GCN-style message passing).
- Each hidden layer must be followed by a ReLU activation.
- The final layer must output class logits (one per class).
- The model must accept node features and an edge index as inputs.

### R3 — Training
- The model must be trained with cross-entropy loss.
- An Adam optimizer must be used.
- Training must run for a configurable number of epochs and print loss per epoch.

### R4 — Evaluation
- After training, accuracy on a held-out test mask must be reported.
- Accuracy must be printed at the end of training.

### R5 — Device Agnostic
- The script must automatically use an available accelerator (MPS, CUDA) or fall back to CPU, consistent with the existing project style.

### R6 — No External Dataset Downloads
- All graph data must be generated synthetically inside the script using only `torch` primitives — no `torch_geometric.datasets` or network calls.
