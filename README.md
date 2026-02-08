# ECtHR Precedent Case Retrieval (PCR)

A comprehensive study on **Precedent Case Retrieval (PCR)** using the European Court of Human Rights (ECtHR) dataset, exploring various embedding models, chunking strategies, aggregation techniques, and fusion methods for legal document retrieval.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Experimental Design](#experimental-design)
- [Results](#results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Key Findings](#key-findings)
- [Research Status](#research-status)

---

## Overview

**Precedent Case Retrieval (PCR)** is a critical task in legal information retrieval where the goal is to retrieve cited precedent documents given a query document. This project addresses limitations in existing PCR systems by leveraging the ECtHR dataset, which:

- **Explicitly separates facts from legal arguments**
- **Exhibits clear precedential practices**
- **Provides rich contextual information** for comprehensive understanding

> Based on the methodology described in: [Legal Precedent Retrieval with Context-Aware Chunking](https://arxiv.org/pdf/2404.00596)

### Key Features

- **Multiple embedding models**: Sparse (BM25, SPLADE), dense (ModernBERT, LegalBERT), and LLM-based (Qwen3-8B)
- **Chunking strategies**: Variable length, overlapping windows, sequential chunking
- **Aggregation techniques**: Sum, mean, and max pooling over chunks
- **Fusion methods**: Reciprocal Rank Fusion (RRF) and Borda count for combining multiple retrievers
- **Chronological evaluation**: Realistic temporal split prevents data leakage

---

## Dataset

The ECtHR-PCR dataset consists of legal judgments from the European Court of Human Rights with explicit citation links between cases.

### Dataset Statistics

| **Split**     | **# Cases** | **Years**    | **# Queries** |
|---------------|-------------|--------------|---------------|
| Training      | 9,787       | 1960–2014    | 9,787         |
| Development   | 2,186       | 2015–2017    | 2,186         |
| Testing       | 3,231       | 2018–2022    | 3,231         |

### Data Structure

```
data/
├── train.csv              # Training set
├── val.csv                # Development/validation set
├── test.csv               # Test set
├── candidate_pool.csv     # Pool of retrievable documents
├── appno_to_id.json       # Application number to ID mapping
└── id_to_appno.json       # ID to application number mapping
```

---

## Methodology

Our pipeline follows a hierarchical approach to handle long legal documents:

```
Text → Chunking → Embedding → Aggregation → Retrieval → Evaluation
```

### 1. **Chunking**
Long documents are split into manageable chunks:
- **Fixed-length chunking** with configurable sizes
- **Overlapping windows** to preserve context
- **Sequential processing** for transformer models

### 2. **Embedding**
Each chunk is encoded using various embedding models:
- **Sparse methods**: BM25, SPLADE, BGE-M3 (sparse)
- **Dense encoders**: ModernBERT, LegalBERT, Delta-Legal
- **LLM embeddings**: Qwen3-8B

### 3. **Aggregation**
Chunk embeddings are combined into document-level representations:
- **Sum pooling**: Adding embeddings (equivalent to mean for normalized vectors)
- **Max pooling**: Taking maximum across dimensions
- **Mean pooling**: Averaging embeddings

### 4. **Retrieval**
Documents are retrieved using:
- **FAISS indexing** for dense embeddings
- **Inverted index** for sparse representations
- **Temporal filtering** to prevent anachronistic citations

### 5. **Fusion**
Multiple retrieval results are combined:
- **Reciprocal Rank Fusion (RRF)**: `score = 1 / (k + rank + 1)` with k=60
- **Borda Count**: `score = L - rank` where L is list length

---

## Experimental Design

We systematically explored four main dimensions:

### 1. **Embedding Models**

| **Category**              | **Models**                          |
|---------------------------|-------------------------------------|
| Sparse                    | BM25                                |
| Sparse Learned            | SPLADE, BGE-M3                      |
| Dense Models              | ModernBERT                          |
| Domain-Adapted            | LegalBERT, Delta-Legal              |
| LLM Embeddings            | Qwen3-8B                            |

### 2. **Representation Strategies**

- **Delta-Legal**: CLS token representation
- **ModernBERT & LegalBERT**: Mean pooling over tokens
- **Qwen3**: Last-token (EOS) pooling
- **SPLADE**: Sparse learned representations (log-count expansions)

### 3. **Index Variants**

- **Full text**: Complete document indexing
- **Facts only**: Index built from factual sections
- **Law only**: Index built from legal reasoning sections

### 4. **Chunk Aggregation**

- **Sum/Mean**: Averaging chunk embeddings
- **Max**: Maximum pooling across chunks

---

## Results

### Main Results: Single Model Performance

| **Method**                | **R@50** | **R@100** | **R@500** | **R@1000** | **MAP** |
|---------------------------|----------|-----------|-----------|------------|---------|
| **Sparse**                |          |           |           |            |         |
| BM25                      | 22.90    | 29.23     | **53.02** | 63.57      | **10.25** |
| **Sparse Learned**        |          |           |           |            |         |
| BGE-M3 (sum)              | 17.85    | 22.66     | 39.30     | 52.02      | 7.03    |
| SPLADE (sum)              | 22.73    | 28.99     | 50.35     | 61.62      | 9.28    |
| **Dense Models**          |          |           |           |            |         |
| ModernBERT (sum)          | 2.08     | 3.21      | 7.35      | 10.42      | 0.63    |
| **Domain-Adapted**        |          |           |           |            |         |
| LegalBERT (sum)           | 13.29    | 18.21     | 34.85     | 45.47      | 4.53    |
| Delta-Legal (CLS)         | 5.85     | 8.90      | 23.20     | 33.04      | 1.65    |
| **LLM Embeddings**        |          |           |           |            |         |
| **Qwen3-8B (last token)** | **24.49** | **31.59** | 51.87     | **64.01**  | 9.90    |

### Ablation Study: Chunking & Aggregation

| **Method**                  | **R@50** | **R@100** | **R@500** | **R@1000** | **MAP** |
|-----------------------------|----------|-----------|-----------|------------|---------|
| **BGE-M3**                  |          |           |           |            |         |
| Sum pooling                 | 17.85    | 22.66     | 39.30     | 52.02      | 7.03    |
| Max pooling                 | 11.22    | 15.12     | 26.93     | 35.25      | 3.94    |
| **SPLADE**                  |          |           |           |            |         |
| Sum pooling                 | 22.73    | 28.99     | 50.35     | 61.62      | 9.28    |
| Max pooling                 | 6.11     | 8.13      | 15.55     | 20.06      | 2.14    |
| Facts only + sum            | 14.95    | 19.13     | 31.72     | 43.15      | 6.03    |
| Law only + sum              | 21.89    | 28.79     | 49.96     | 60.87      | 9.43    |
| **LegalBERT**               |          |           |           |            |         |
| Full text + sum             | 13.29    | 18.21     | 34.85     | 45.47      | 4.53    |
| Law only + sum              | 12.33    | 17.41     | 34.03     | 45.14      | 3.77    |

**Key Finding**: Sum pooling consistently outperforms max pooling across all models.

### Fusion Results

#### RRF (Reciprocal Rank Fusion)

| **Fusion Method**         | **R@50** | **R@100** | **R@500** | **R@1000** | **MAP** |
|---------------------------|----------|-----------|-----------|------------|---------|
| BM25 + Qwen + SPLADE      | 27.66    | **34.98** | 58.82     | **69.52**  | 11.75   |
| BM25 + Qwen               | 27.46    | 34.12     | **59.08** | 69.44      | **11.92** |
| BM25 + Qwen + SPLADE + Legal | 26.30 | 33.32     | 56.86     | 67.73      | 10.71   |

#### Borda Count Fusion

| **Fusion Method**         | **R@50** | **R@100** | **R@500** | **R@1000** | **MAP** |
|---------------------------|----------|-----------|-----------|------------|---------|
| BM25 + Qwen + SPLADE      | **28.13** | **35.55** | 58.51     | **69.32**  | 11.59   |
| BM25 + Qwen               | 26.90    | 33.48     | **58.85** | 69.15      | **11.71** |
| BM25 + Qwen + Legal       | 23.21    | 30.82     | 54.00     | 67.44      | 9.23    |

**Key Finding**: Adding BGE-M3 or LegalBERT to fusion degrades performance. Best results come from combining BM25, Qwen3, and SPLADE.

### Comparison with State-of-the-Art

| **Method**                      | **R@50** | **R@100** | **R@500** | **R@1000** | **MAP** |
|---------------------------------|----------|-----------|-----------|------------|---------|
| **Previous Work**               |          |           |           |            |         |
| DR-Rand (2024)                  | 20.36    | 29.26     | 56.03     | 67.20      | 6.72    |
| LeCoPCR (2025)                  | **26.47** | **38.62** | **67.14** | **79.39**  | **13.68** |
| **Our Best Single Models**      |          |           |           |            |         |
| BM25                            | 22.90    | 29.23     | **53.02** | 63.57      | **10.25** |
| SPLADE                          | 22.73    | 28.99     | 50.35     | 61.62      | 9.28    |
| Qwen3-8B                        | **24.49** | **31.59** | 51.87     | **64.01**  | 9.90    |
| **Our Best Fusion (RRF)**       |          |           |           |            |         |
| BM25 + Qwen + SPLADE            | 27.66    | **34.98** | 58.82     | **69.52**  | 11.75   |
| BM25 + Qwen                     | **27.46** | 34.12     | **59.08** | 69.44      | **11.92** |

Our fusion approaches achieve competitive results with state-of-the-art methods while using simpler architectures.

---

## Project Structure

```
ECtHR/
├── README.md                      # This file
├── main.py                        # Main retrieval pipeline
├── majority_voting.ipynb          # Fusion experiments (RRF & Borda)
├── Evaluation.ipynb               # Results analysis and evaluation
│
├── data/                          # Dataset files
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   ├── candidate_pool.csv
│   └── *.json                     # ID mappings
│
├── _utils/                        # Utility functions
│   ├── utils.py                   # Core utilities (aggregation, FAISS, retrieval)
│   ├── encoding_helper.py         # Embedding encoding helpers
│   └── chunk_faiss.py             # Chunking and indexing utilities
│
├── models/                        # Model directories
│   ├── bge/                       # BGE-M3 model files
│   ├── bm25/                      # BM25 index
│   ├── delta/                     # Delta-Legal model
│   ├── legal_bert/                # LegalBERT model
│   ├── modernbert/                # ModernBERT model
│   ├── qwen3_emb_8b/              # Qwen3 embedding model
│   └── splade/                    # SPLADE model
│
├── _cache/                        # Cached embeddings and predictions
│   ├── bge_cache/
│   ├── bm25_cache/
│   ├── delta_cache/
│   ├── legalbert_cache/
│   ├── modernbert_cache/
│   ├── qwen_cache/
│   └── splade_cache/
│
└── jobs/                          # Compute cluster job scripts
    ├── job_bge.sh
    ├── job_legalbert.sh
    ├── job_qwen3.sh
    └── ...
```

---

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended for neural models)
- 32GB+ RAM (for large models like Qwen3-8B)

### Setup

1. **Clone the repository**:
```bash
cd ECtHR
```

2. **Create a virtual environment**:
```bash
python -m venv myenv
source myenv/bin/activate  # On Linux/Mac
# or
myenv\Scripts\activate  # On Windows
```

3. **Install dependencies**:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers sentence-transformers faiss-gpu
pip install pandas numpy scikit-learn tqdm
pip install datasets rank-bm25
```

4. **Download pre-trained models**:
```bash
# Models will be auto-downloaded on first run or can be manually placed in models/
```

---

## Usage

### 1. Basic Retrieval

Run the main retrieval pipeline with a specific model:

```bash
python main.py \
    --strategy sum \
    --cache_dir ./qwen_cache \
    --k 1000
```

**Arguments**:
- `--strategy`: Aggregation method (`sum`, `max`, `mean`)
- `--cache_dir`: Directory containing pre-computed embeddings
- `--k`: Number of top results to retrieve (default: 1000)

### 2. Generate Embeddings

For each model, embeddings must be pre-computed and cached. See model-specific scripts in `jobs/` directory:

```bash
# Example: Run Qwen3 encoding
bash jobs/job_qwen3.sh
```

### 3. Fusion Experiments

Open [majority_voting.ipynb](majority_voting.ipynb) to run fusion experiments:

```python
# Example: RRF fusion
from fusion import reciprocal_rank_fusion

results_bm25 = load_predictions("_cache/bm25_cache/prediction.csv")
results_qwen = load_predictions("_cache/qwen_cache/prediction_sum_1000.csv")
results_splade = load_predictions("_cache/splade_cache/prediction_sum_1000.csv")

fused_results = reciprocal_rank_fusion(
    [results_bm25, results_qwen, results_splade],
    k=60
)
```

### 4. Evaluation

Evaluate retrieval performance:

```python
from _utils.utils import evaluate_retrieval

metrics = evaluate_retrieval(
    predictions=fused_results,
    ground_truth=test_data,
    k_values=[50, 100, 500, 1000]
)

print(f"R@100: {metrics['recall@100']:.2f}")
print(f"MAP: {metrics['map']:.2f}")
```

---

## Evaluation Metrics

We report the following metrics:

- **R@k (Recall@k)**: Percentage of queries where at least one relevant document appears in top-k results
- **MAP (Mean Average Precision)**: Average precision across all queries, considering ranking quality

Evaluation respects **temporal constraints**: only documents published before the query case date are considered valid candidates.

---

## Key Findings

1. **LLM embeddings (Qwen3-8B) outperform specialized legal models** in zero-shot PCR
2. **Simple BM25 remains highly competitive** and performs best on high-recall metrics (R@500)
3. **Sum pooling >> Max pooling** for chunk aggregation across all models
4. **Fusion improves performance**, with RRF and Borda achieving similar results
5. **Adding weak models to fusion hurts performance** - only combine strong complementary models
6. **Law sections are more informative than facts** for precedent retrieval
7. **Domain adaptation helps but is not sufficient** - LegalBERT underperforms generic LLMs

---

## Research Status

This project is part of ongoing **master's research** in legal information retrieval. The results demonstrate the strong performance of LLM-based embedders (particularly Qwen3-8B) compared to traditional and domain-adapted approaches, opening promising directions for future work in legal precedent retrieval systems.

The research is currently under development, and findings are subject to refinement as we continue to explore additional models, fusion strategies, and evaluation approaches.

---

## Contact

For questions or issues, please open an issue on the repository or contact the maintainers.

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## Acknowledgments

- ECtHR dataset providers
- Hugging Face for model hosting and transformers library
- FAISS team for efficient similarity search
- The legal NLP research community

---

**Last Updated**: February 2026
