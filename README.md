# 🧪 CID-GCN: Effective Graph Convolutional Networks for Chemical-Induced Disease Relation Extraction

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)

This project implements **CID-GCN**, a specialized Graph Convolutional Network architecture designed for extracting relations between Chemicals and Diseases from biomedical literature. It features a heterogeneous document-level graph that captures long-range dependencies across multiple sentences, providing state-of-the-art results on the **BioCreative V CDR** dataset.

---

## 🚀 Key Features

- **Multi-Dimensional Comparison**: Implementations of 11 different architectures:
  - **Proposed**: Gated CID-GCN
  - **Graph Baselines**: Plain GCN, Residual GCN, Dense GCN
  - **Sequential Baselines**: RNN, LSTM, GRU (Unidirectional & Bidirectional)
  - **Hybrid**: BiLSTM with Multi-Head Attention
- **Heterogeneous Graph Construction**: Captures relations between Mentions, Entities (Concepts), and Sentences.
- **Full Research Pipeline**: From PubTator parsing to multi-faceted evaluation (Precision, Recall, F1).
- **Visualization Suite**: Comprehensive plotting for dataset statistics and model performance comparison.

---

## 📂 Project Structure

```text
cid_gcn_project/
├── CDR_Data/               # Official BioCreative V CDR Dataset
├── models/                 # Pre-trained .pt checkpoints for 11 variants
├── src/cid_gcn/            # Core Modlar Python Source
│   ├── cdr_parser.py       # BioCreative V CDR PubTator parser
│   ├── configs.py          # Centralized Model Hyperparameters
│   ├── graph.py            # Heterogeneous Graph Construction logic
│   ├── layers.py           # Gated and Plain GCN Layer definitions
│   ├── models.py           # Implementation of CID-GCN Variants
│   ├── metrics.py          # Custom extraction performance utilities
│   └── trainer.py          # Training and Evaluation harness
├── scripts/                # Execution Scripts
│   ├── run_experiments.py  # Benchmark all GCN variants
│   └── run_cdr_experiments.py # Specific CDR dataset benchmark
├── code.ipynb              # Comprehensive Research Notebook & Visualizations
└── requirements.txt        # Project Dependencies
```

---

## 🛠️ Performance Benchmark

The Gated CID-GCN remains the top performer by effectively managing gradient flow through long paths in the heterogeneous graph.

| Model Architecture | Precision | Recall | **F1 Score** |
| :--- | :---: | :---: | :---: |
| **CID-GCN (Gated)** | **0.859** | **0.870** | **0.865** |
| CID-GCN (Plain) | 0.631 | 0.728 | 0.676 |
| BiLSTM+Attention | 0.512 | 0.589 | 0.548 |
| BiLSTM | 0.485 | 0.506 | 0.495 |

---

## 🏁 Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ installed.

### 2. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/achrafS133/cid_gcn_project.git
cd cid_gcn_project
python -m venv .venv
source .venv/bin/activate  # On Windows use: .\.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Usage
**Run the Full Benchmark:**
```bash
python scripts/run_experiments.py
```

**Run Interactive Research:**
Open `code.ipynb` in VS Code or Jupyter Notebook to explore data, visualize graphs, and iterate on model architectures.

---

## 📜 Methodology

CID-GCN constructs a heterogeneous graph for each document:
- **Mention Nodes**: Specific occurrences of chemicals/diseases.
- **Entity Nodes**: Unique concepts (MeSH IDs) that group mentions.
- **Sentence Nodes**: Captures contextual info per sentence.

**Edge Types:**
1. Mention <-> Mention (Intra-sentence)
2. Mention <-> Sentence (Contextual)
3. Mention <-> Entity (Concept Mapping)
4. Sentence <-> Sentence (Document Structure)
5. Entity <-> Entity (Document-level context)

---

## 📖 Citation

If you use this work in your research, please refer to the original paper:
> *CID-GCN: an effective graph convolutional networks for chemical-induced disease relation extraction.*

---

<div align=\"center\">
  Made with ❤️ for Biomedical NLP Research
</div>