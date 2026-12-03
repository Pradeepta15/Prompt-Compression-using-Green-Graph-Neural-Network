# Green Syntax-GNN

### Prompt Compression Using Graph Neural Networks

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-FF7C00)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)

## Overview

Green Syntax-GNN is a lightweight, syntax-aware prompt compression framework that uses Graph Neural Networks (GNNs) to remove redundant input tokens, preserve essential information, and explore energy-efficient Large Language Model (LLM) inference.

The framework performs question-independent compression, allowing compressed contexts to be reused across multiple questions without repeating the compression process.

## Key Features

- Question-independent prompt compression
- GraphSAGE-based token classification
- Syntax-aware graph construction
- Protected importance-based token pruning
- Reusable compressed contexts
- Accuracy, latency, and energy evaluation
- Interactive Gradio interface

## System Architecture

```mermaid
flowchart TD
    A[Original Input Context] --> B[spaCy Dependency Parsing]
    B --> C[Syntax-Semantic Graph Construction]
    C --> D[Node Feature Extraction]
    D --> E[GraphSAGE Classifier]
    E --> F[KEEP / REMOVE Probabilities]
    F --> G[Protected Token Pruning]
    G --> H[Compressed Context]
    H --> I[Qwen2.5-1.5B-Instruct]
    Q[User Question] --> I
    I --> J[Generated Answer]

    style A fill:#1565c0,color:#fff
    style B fill:#1976d2,color:#fff
    style C fill:#6a1b9a,color:#fff
    style D fill:#7b1fa2,color:#fff
    style E fill:#00897b,color:#fff
    style F fill:#00838f,color:#fff
    style G fill:#ef6c00,color:#fff
    style H fill:#2e7d32,color:#fff
    style I fill:#455a64,color:#fff
    style Q fill:#546e7a,color:#fff
    style J fill:#1565c0,color:#fff
```

## Training Workflow

```mermaid
flowchart TD
    A[MeetingBank Dataset] --> B[Original and Compressed Text]
    B --> C[Token Alignment]
    C --> D[KEEP / REMOVE Labels]
    D --> E[Graph Construction]
    E --> F[GraphSAGE Training]
    F --> G[Development Set Evaluation]
    G --> H[Pruning Budget Calibration]
    H --> I[Trained GNN Model]

    style A fill:#1565c0,color:#fff
    style B fill:#1976d2,color:#fff
    style C fill:#6a1b9a,color:#fff
    style D fill:#7b1fa2,color:#fff
    style E fill:#00838f,color:#fff
    style F fill:#00897b,color:#fff
    style G fill:#ef6c00,color:#fff
    style H fill:#f57c00,color:#fff
    style I fill:#2e7d32,color:#fff
```

## Datasets

| Dataset | Purpose | Download |
|---|---|---|
| MeetingBank-LLMCompressed | Model training and calibration | [Hugging Face](https://huggingface.co/datasets/microsoft/MeetingBank-LLMCompressed) |
| HotpotQA | Question-answering evaluation | [Hugging Face](https://huggingface.co/datasets/hotpotqa/hotpot_qa) |

The datasets can be downloaded directly from Hugging Face or loaded programmatically using the `datasets` library.

```python
from datasets import load_dataset

meetingbank = load_dataset(
    "microsoft/MeetingBank-LLMCompressed",
    split="train"
)

hotpotqa = load_dataset(
    "hotpotqa/hotpot_qa",
    "distractor",
    split="validation"
)
```

## Compression Methods

The framework compares four approaches using the same downstream language model:

- Original uncompressed context
- Rule-based compression
- LLMLingua-2
- Green Syntax-GNN (Proposed)

## Trial Run Results

The following results were obtained during a live trial using the interactive Gradio interface.

| Method | Context Tokens | Token Reduction | Compression Latency | Energy (J) | Tokens Removed/J |
|---|---:|---:|---:|---:|---:|
| Original | 90 | 0.00% | 0.00 ms | 70.0 | 0.00 |
| Rule-based | 69 | 23.33% | 43.43 ms | 88.7 | 0.24 |
| LLMLingua-2 | 64 | 28.89% | 58.49 ms | 101.5 | 0.26 |
| Green Syntax-GNN | **59** | **34.44%** | 49.01 ms | 71.2 | **0.44** |

### Key Highlights

- **34.44%** context-token reduction.
- **29.9%** lower estimated energy consumption than LLMLingua-2.
- **19.7%** lower estimated energy consumption than rule-based compression.
- **16.2%** faster compression than LLMLingua-2.
- Highest tokens removed per joule among the evaluated methods.
- **100% Exact Match and Token F1** across all four methods for the trial question.

> These results represent a live demonstration on a sample paragraph, not aggregate benchmark results. Estimated energy consumption was slightly higher than the original uncompressed approach. Performance may vary depending on input length, complexity, and hardware.

## Interactive Demo

The Gradio interface allows users to:

- Enter custom input paragraphs.
- Compare original and compressed contexts.
- Visualize token reduction, latency, and estimated energy consumption.
- Evaluate generated answers using Exact Match and Token F1.
- Reuse compressed contexts for multiple questions.

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Graph Learning | PyTorch Geometric, GraphSAGE |
| Natural Language Processing | spaCy |
| Language Model | Qwen2.5-1.5B-Instruct |
| Baseline Compression | LLMLingua-2 |
| Energy Estimation | CodeCarbon |
| Visualization | Matplotlib |
| User Interface | Gradio |
| Execution Environment | Google Colab, NVIDIA T4 GPU |

## Getting Started

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1pn58oyWF6JCW229cVHb00rv1-AS9-Cjg)

1. Open the project notebook in Google Colab.
2. Enable a GPU runtime (NVIDIA T4 recommended).
3. Run the dependency installation and dataset loading cells.
4. Train or load the GNN compression model.
5. Run the evaluation cells.
6. Launch the Gradio interface and experiment with custom inputs.

## Potential Applications

- Retrieval-Augmented Generation (RAG)
- Document question answering
- Long-context LLM applications
- Reusable document compression
- Resource-efficient AI systems

## Future Improvements

- Model quantization and structured weight pruning
- Knowledge distillation
- Adaptive compression budgets
- Sparse graph processing
- Larger and more diverse training datasets
- Multi-question energy efficiency evaluation

## References

- [GraphSAGE: Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216)
- [LLMLingua](https://arxiv.org/abs/2310.05736)
- [LLMLingua-2](https://arxiv.org/abs/2403.12968)
- [Sentence Compression Using BERT and Graph Convolutional Networks](https://doi.org/10.3390/app11219910)
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)
- [HotpotQA](https://arxiv.org/abs/1809.09600)
- [CodeCarbon](https://codecarbon.io/)

---

**Green Syntax-GNN — Exploring efficient and information-preserving prompt compression through graph-based learning.**
