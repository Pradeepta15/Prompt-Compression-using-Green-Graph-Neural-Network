# Green Syntax-GNN

### Prompt Compression Using Graph Neural Networks

A syntax-aware, question-independent prompt compression framework designed to reduce input tokens while preserving essential information and exploring energy-efficient Large Language Model (LLM) inference.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1pn58oyWF6JCW229cVHb00rv1-AS9-Cjg)

## Overview

Large Language Models require significant computational resources when processing lengthy input prompts. Green Syntax-GNN addresses this challenge by identifying and removing redundant tokens using grammatical relationships, semantic features, and Graph Neural Networks (GNNs).

Unlike question-dependent compression, the proposed approach generates reusable compressed contexts that can support multiple questions without repeating the compression process.

## Key Features

- Question-independent prompt compression
- Syntax-aware graph construction
- GraphSAGE-based token classification
- Protected importance-based token pruning
- Reusable compressed contexts
- Factual accuracy evaluation
- Energy consumption estimation
- Interactive Gradio interface
- Comparison with existing compression techniques

## System Architecture

```mermaid
flowchart TD
    A[Original Context] --> B[spaCy NLP Processing]
    B --> C[Syntax-Semantic Graph Construction]
    C --> D[352-Dimensional Node Features]
    D --> E[GraphSAGE Classifier]
    E --> F[KEEP and REMOVE Probabilities]
    F --> G[Protected Token Pruning]
    G --> H[Compressed Context]
    H --> I[Qwen2.5-1.5B-Instruct]
    J[User Question] --> I
    I --> K[Generated Answer]
    K --> L[Performance Evaluation]

    style A fill:#1565c0,color:#fff
    style C fill:#6a1b9a,color:#fff
    style E fill:#00897b,color:#fff
    style G fill:#ef6c00,color:#fff
    style H fill:#2e7d32,color:#fff
    style L fill:#1565c0,color:#fff
```

## Graph Construction

Each input token is represented as a graph node. Connections capture four types of relationships:

- Syntactic dependency edges
- Sequential token edges
- Repeated lemma edges
- Sentence hub connections

Node features include static word embeddings, part-of-speech information, dependency labels, and lexical characteristics.

## Training Pipeline

```mermaid
flowchart TD
    A[MeetingBank Dataset] --> B[Original and Compressed Text]
    B --> C[Token Alignment]
    C --> D[KEEP and REMOVE Labels]
    D --> E[Graph Construction]
    E --> F[GraphSAGE Training]
    F --> G[Development Set Evaluation]
    G --> H[Pruning Budget Calibration]
    H --> I[Trained Compression Model]

    style A fill:#1565c0,color:#fff
    style D fill:#6a1b9a,color:#fff
    style F fill:#00897b,color:#fff
    style H fill:#ef6c00,color:#fff
    style I fill:#2e7d32,color:#fff
```

### Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | GraphSAGE |
| Input features | 352 |
| Hidden dimensions | 96 |
| GraphSAGE layers | 2 |
| Training epochs | 12 |
| Optimizer | AdamW |
| Learning rate | 0.002 |
| Batch size | 8 |
| Loss function | Cross-entropy |
| Random seed | 42 |

## Datasets

| Dataset | Purpose |
|---|---|
| MeetingBank-LLMCompressed | Supervised training and development calibration |
| HotpotQA | Downstream question-answering evaluation |

## Compression Methods

The framework compares four approaches under a common inference configuration:

1. Original uncompressed context
2. Rule-based compression
3. LLMLingua-2
4. Green Syntax-GNN

All methods use Qwen2.5-1.5B-Instruct for answer generation.

## Experimental Results

The following results are based on a 30-question HotpotQA benchmark.

| Method | Token Reduction | Exact Match | Token F1 | Energy (J/question) |
|---|---:|---:|---:|---:|
| Original | 0.00% | 40.00% | 49.22% | 29.40 |
| Rule-based | 8.72% | 43.33% | 53.42% | 42.67 |
| LLMLingua-2 | 30.19% | 40.00% | 49.43% | 39.27 |
| Green Syntax-GNN | **31.87%** | 40.00% | 45.57% | 47.76 |

### Key Findings

- Green Syntax-GNN achieved the highest input-token reduction among the evaluated methods.
- Exact Match remained equal to the original uncompressed approach.
- Approximately 490 input tokens were removed per question on average.
- Compression overhead increased total estimated energy consumption in the single-question benchmark.
- Reusing compressed contexts across multiple questions presents an opportunity for amortizing compression overhead.

## Interactive Demonstration

The Gradio interface allows users to:

- Enter custom input paragraphs.
- Compare compressed outputs across all four methods.
- Visualize token reduction and compression latency.
- Compare estimated energy consumption.
- Evaluate generated answers against expected answers.
- Reuse compressed contexts for multiple questions.

### Live Demonstration Results

| Method | Context Tokens | Reduction | Estimated Energy |
|---|---:|---:|---:|
| Original | 90 | 0.00% | 70.0 J |
| Rule-based | 69 | 23.33% | 88.7 J |
| LLMLingua-2 | 64 | 28.89% | 101.5 J |
| Green Syntax-GNN | **59** | **34.44%** | 71.2 J |

In this demonstration, Green Syntax-GNN consumed approximately 29.9% less estimated energy than LLMLingua-2 while achieving greater token reduction.

All four methods correctly answered the demonstration question.

These results represent an individual demonstration rather than a general guarantee of energy savings or accuracy.

## Evaluation Metrics

- Exact Match (EM)
- Token F1 score
- Input-token reduction
- Compression latency
- LLM inference latency
- Total execution latency
- Estimated energy consumption
- Energy savings
- Tokens removed per joule

Energy consumption is estimated using CodeCarbon.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch |
| Graph learning | PyTorch Geometric |
| Natural language processing | spaCy |
| Graph architecture | GraphSAGE |
| Language model | Qwen2.5-1.5B-Instruct |
| Baseline compression | LLMLingua-2 |
| Energy estimation | CodeCarbon |
| Data processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Interactive interface | Gradio |
| Execution environment | Google Colab, NVIDIA T4 GPU |

## Getting Started

1. Open the project notebook using the Google Colab link.
2. Select a GPU-enabled runtime.
3. Install the required dependencies using the notebook cells.
4. Load the datasets and language models.
5. Train or load the GNN compression model.
6. Run the benchmark evaluation.
7. Launch the Gradio interface to test custom inputs.

## Potential Applications

- Retrieval-Augmented Generation (RAG)
- Document question answering
- Long-context LLM applications
- Reusable document compression
- Resource-constrained AI systems

## Future Improvements

- Quantization-aware training
- Structured model weight pruning
- Knowledge distillation
- Adaptive compression budgets
- Sparse graph processing
- Larger and more diverse training datasets
- Multi-question energy efficiency evaluation

## References

- [LLMLingua](https://arxiv.org/abs/2310.05736)
- [LLMLingua-2](https://aclanthology.org/2024.findings-acl.57/)
- [Sentence Compression Using BERT and Graph Convolutional Networks](https://doi.org/10.3390/app11219910)
- [GraphSAGE](https://arxiv.org/abs/1706.02216)
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)
- [HotpotQA](https://arxiv.org/abs/1809.09600)
- [CodeCarbon](https://codecarbon.io/)

---

Green Syntax-GNN — Exploring efficient and information-preserving prompt compression through graph-based learning.
