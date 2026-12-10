# 🕸️ Graph Neural Network (GNN) for Semi-Supervised Node Classification

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%20Custom%20Layers-FF6F00?logo=tensorflow&logoColor=white)
![Task](https://img.shields.io/badge/Deep%20Learning-Graph%20Neural%20Networks-blueviolet)

A custom **Graph Convolutional Network (GCN)** implemented from scratch in TensorFlow/Keras to perform **semi-supervised binary node classification** on a graph of $N = 1,490$ nodes, predicting unknown node labels via iterative neighborhood message passing.

---

## 📌 Project Overview

In partially labeled graphs, node identities depend heavily on local neighborhood topology. This project builds a custom `GraphConvLayer` and `GNNNodeClassifier` model in Keras, training on known labeled nodes ($y \in \{-1, 1\}$) while propagating structural representations across the entire graph to classify unlabeled nodes ($y = 0$).

### Key Highlights
* **Memory-Efficient Sparse Graph Representation:** Replaces dense $N \times N$ adjacency matrices with a compact edge-list tensor (`[2, num_edges]`), significantly reducing memory overhead and runtime.
* **Custom Message-Passing Layer (`GraphConvLayer`):** Implements explicit **Prepare**, **Aggregate** (`unsorted_segment_mean` / `sum` / `max`), and **Update** phases with residual message addition and $L_2$ embedding normalization.
* **Stratified Cross-Validation & Transductive Inference:** Evaluates generalization across labeled nodes using **5-Fold Stratified Cross-Validation** before inferring binary classes ($\{-1, 1\}$) for all unlabeled nodes.

---

## 📂 Repository Structure

```text
GNN-Node-Classification/
├── GNN_Node_Classification.ipynb    # Main Jupyter/Colab notebook
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation
```

*(Note: The original university dataset endpoint `input_data.zip` used during the exam session was subsequently updated by the course instructor for later exams.)*

---

## 🛠️ Methodology & Architecture

### 1. Graph & Feature Preprocessing
* **Sparse Edge List:** Graph edges are transposed and formatted into a 2-row integer tensor (`edges[0]` source nodes, `edges[1]` target neighbors).
* **Node Features:** Each node ($N = 1,490$) is encoded as a 3-dimensional one-hot feature vector corresponding to its initial state ($-1 \rightarrow [1, 0, 0]$, $0 \rightarrow [0, 1, 0]$, $1 \rightarrow [0, 0, 1]$).
* **Binary Targets:** Labeled nodes are mapped to binary targets ($y = 1 \rightarrow 1.0$, $y = -1 \rightarrow 0.0$) for `BinaryCrossentropy` optimization.

### 2. Custom Graph Convolutional Layer (`GraphConvLayer`)
Built by subclassing `tf.keras.layers.Layer`, each convolutional block executes three sequential operations:
1. **Prepare:** Transforms neighbor embeddings via an MLP (`ReLU`, `HeNormal` initialization, $L_2$ regularization $\lambda = 0.001$, `Dropout`) and scales messages by normalized edge weights.
2. **Aggregate:** Aggregates incoming neighbor messages per node using segment reductions (`mean`, `sum`, or `max`).
3. **Update:** Combines current node representations with aggregated neighbor messages ($h = h_{\text{node}} + m_{\text{agg}}$), applies an update MLP, and normalizes embeddings via `tf.nn.l2_normalize`.

### 3. Full Classifier (`GNNNodeClassifier`) & Training
* **Architecture Flow:** `Preprocess MLP` $\rightarrow$ `GraphConvLayer 1` $\rightarrow$ `GraphConvLayer 2` $\rightarrow$ `Postprocess MLP` $\rightarrow$ `Dense(1, activation="sigmoid")`.
* **Validation Protocol:** Evaluated via **5-Fold Stratified Cross-Validation** (`hidden_units = [32, 32]`, `dropout_rate = 0.2`, `epochs = 50`, full-batch training over labeled fold indices) with the `Adam` optimizer (`lr = 0.01`, `weight_decay = 1e-4`) and `BinaryAccuracy`.
* **Inference:** Extracts unlabeled node indices (`y == 0`), computes predicted probabilities over the full graph structure, and maps outputs ($\ge 0.5$) back to $\{-1, 1\}$.

---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Ale09Mont30/GNN-Node-Classification.git](https://github.com/Ale09Mont30/GNN-Node-Classification.git)
   cd GNN-Node-Classification
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Inspect or run the notebook:**
   Open `GNN_Node_Classification.ipynb` in Google Colab, Jupyter Notebook, or VS Code to inspect the model architecture and run the pipeline on a compatible `(node_ids, labels, y, edges)` graph dataset.

---

## 👤 Author

**Alessandro Montini**  
GitHub: [@Ale09Mont30](https://github.com/Ale09Mont30)
