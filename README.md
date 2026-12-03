Green Syntax-GNN
Question-independent prompt compression using Graph Neural Networks (GNNs)

A master's computer science research project at Georgia State University exploring syntax-aware prompt compression for energy-efficient Large Language Model (LLM) inference.

Overview
Long prompts increase the computational cost of LLM inference. Green Syntax-GNN learns to identify removable words using grammatical dependencies and static word embeddings while protecting important factual tokens. Unlike question-dependent compression, it compresses a document without seeing the question, allowing the compressed context to be reused for multiple queries.
System architecture

```mermaid
flowchart TD
    A[Original context] --> B[spaCy tokenization and dependency parsing]
    B --> C[Document graph and node features]
    C --> D[Two-layer GraphSAGE classifier]
    D --> E[KEEP probability ranking]
    E --> F[Protected-token pruning]
    F --> G[Compressed context]
    G --> H[Qwen2.5-1.5B-Instruct]
    Q[User question] --> H
    H --> I[Generated answer]
```
The graph uses dependency, adjacency, repeated-lemma and sentence-hub edges. Each word is represented using 352 features, including 300-dimensional static embeddings, grammatical labels and lexical indicators. Named entities, numbers, proper nouns, negations and other protected tokens are retained. The compressor preserves original word order and does not generate new text.
Training workflow

- Align original and compressed MeetingBank passages to create KEEP/REMOVE labels.
- Train a two-layer GraphSAGE model with 96-dimensional hidden representations for 12 epochs using AdamW.
- Calibrate the pruning budget on development data with a target of at least 90% reference KEEP recall.
- Apply the learned compressor to unseen contexts without using the question.
Datasets
Dataset	Purpose
MeetingBank-LLMCompressed	Supervised training and development calibration using paired original and compressed passages
HotpotQA (distractor validation split)	Downstream multi-hop question-answering evaluation; 30 questions, four methods


Experimental results
All methods use the same Qwen2.5-1.5B-Instruct model. The saved benchmark evaluates 120 answers across 30 questions and four methods.
Method	Mean input tokens	Reduction	Exact Match	Token F1	Energy (J/question)
Original	1518.97	0.00%	40.00%	49.22%	29.40
Rule-based	1383.83	8.72%	43.33%	53.42%	42.67
LLMLingua-2	1057.03	30.19%	40.00%	49.43%	39.27
Green Syntax-GNN	1029.07	31.87%	40.00%	45.57%	47.76



The proposed method achieves the largest mean token reduction while matching the original context's aggregate Exact Match score. Its Token F1 is lower, and graph construction and compression overhead increase estimated energy in this benchmark. Net energy savings have not been established.
Interactive Gradio demo
The interface compares original, rule-based, LLMLingua-2 and GNN contexts, displays compression and energy metrics, and evaluates answers against a user-provided reference.

In the illustrated synthetic example, the GNN reduces context tokens from 90 to 59 (34.44%) and all methods answer the establishment-year question correctly. The GNN uses less estimated energy than the two compression baselines in this example, but slightly more than the original. This single example is not a general accuracy or energy benchmark.
Evaluation metrics
- Exact Match (EM): percentage of normalized answers identical to their reference answers.
- Token F1: harmonic mean of word-overlap precision and recall.
- Token reduction: percentage of input tokens removed.
- Latency: compression and inference execution time.
- Energy: estimated joules per operation using CodeCarbon.
- Energy savings: relative energy reduction against the original method.
- Tokens removed per joule: compression efficiency relative to estimated energy cost.
Technology stack
Python · PyTorch · PyTorch Geometric · spaCy · Hugging Face Transformers and Datasets · Qwen2.5 · LLMLingua-2 · CodeCarbon · Gradio · Google Colab
Getting started
1. Open the project notebook in Google Colab.
2. Select a GPU runtime (a T4 was used for the project).
3. Execute the notebook's setup and model-loading cells, then follow its training or checkpoint-loading workflow.
4. Run the benchmark and Gradio demonstration cells. Access to the notebook and any saved checkpoints may be required.
Future work
- Quantization-aware training, structured weight pruning and knowledge distillation to reduce computational overhead.
- More efficient sparse graph processing and caching for repeated queries.
- Larger evaluation datasets and accuracy-aware, document-adaptive compression.
- Repeated energy measurements and controlled reuse experiments to establish potential energy savings.
Research references
- GraphSAGE — Inductive Representation Learning on Large Graphs
- LLMLingua-2
- Qwen2.5 Technical Report
- HotpotQA
- CodeCarbon
Author
Pradeepta Sanagarapu — M.S. Computer Science, Georgia State University
Faculty advisor: Prof. Yanqing Zhang
