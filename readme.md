```markdown
# Multimodal Speech & Text Emotion Recognition (TESS)

This repository contains a full-stack deep learning implementation for an emotion recognition system that leverages both auditory and textual modalities. Using the Toronto Emotional Speech Set (TESS), the project analyzes and compares high-dimensional features extracted through specialized architectural blocks, then combines them using a feature-level late fusion strategy.

---

## 1. Project Directory Structure

Ensure your workspace matches the following layout before running code or parsing files:

```text
project/
├── models/
│   ├── speech_pipeline/
│   │   ├── train.py              # Audio parsing, MFCC processing, and BiLSTM training
│   │   └── test.py               # Evaluates audio and saves speech_temporal_embeddings.npy
│   │
│   ├── text_pipeline/
│   │   ├── train.py              # DistilBERT linguistic fine-tuning
│   │   └── test.py               # Evaluates text and saves text_context_embeddings.npy
│   │
│   └── fusion_pipeline/
│       ├── train.py              # Coordinated dual-branch joint training
│       └── test.py               # Evaluates multimodal and saves multimodal_fusion_embeddings.npy
│
├── results/
│   ├── text_pipeline_metrics.txt         # Text-only metrics
│   ├── speech_pipeline_metrics.txt       # Speech-only metrics
│   ├── multimodal_pipeline_metrics.txt   # Fusion classification report
│   │
│   ├── text_context_embeddings.npy       # Contextual text embedding vectors
│   ├── speech_temporal_embeddings.npy     # Temporal speech embedding vectors
│   ├── multimodal_fusion_embeddings.npy   # Joint fusion embedding vectors
│   ├── speech_true_labels.npy             # Ground-truth label array
│   │
│   └── plots/                             # t-SNE evaluation visual graphs
│       ├── text_context_embeddings.png    
│       ├── speech_temporal_embeddings.png 
│       └── multimodal_fusion_embeddings.png
│
├── README.md                      # Project overview and report
└── requirements.txt               # Dependency list
```

---

## 2. Deep Learning Project Report

### Part A: Architecture Decisions

#### I. Contextual Modeling Block (Text Pipeline)

* **Architecture:** DistilBERT Base (`distilbert-base-uncased`) with a single linear classification head.
* **Justification:** Standard Transformer models such as BERT-Base carry large parameter counts and can overfit on uniform text inputs. DistilBERT retains most of BERT’s contextual learning capacity while reducing size by about 40%. The final hidden state of the `[CLS]` token produces a 768-dimensional embedding that captures the semantic and syntactic properties of each sentence.

#### II. Temporal Modeling Block (Speech Pipeline)

* **Architecture:** 40-channel Mel-frequency cepstral coefficients (MFCCs) processed by a 2-layer bidirectional LSTM.
* **Justification:** Raw audio contains redundant temporal structure. MFCCs compress audio into perceptually relevant spectral features, and a BiLSTM processes the sequence in both forward and backward directions. Concatenating both final hidden states yields a 256-dimensional summary vector that preserves dynamic intonational patterns.

#### III. Joint Fusion Block (Multimodal Pipeline)

* **Architecture:** Late-fusion feature concatenation followed by an MLP.
* **Justification:** Early fusion can force the model to merge raw modalities before each branch has learned a stable representation. Late fusion preserves modality-specific features first, then concatenates them into a joint vector of `768 + 256 = 1024` dimensions. The fusion MLP typically follows: `Linear(1024 -> 256) -> ReLU -> Dropout(0.3) -> Linear(256 -> 64) -> ReLU -> Linear(64 -> 7)`.

---

### Part B: Experiments & Comparisons

All models were evaluated on the same validation split of 1,120 holdout samples with `random_state=42`.

| System Variant | Validation Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
| --- | --- | --- | --- | --- |
| **Text-Only Pipeline** | 14.29% | 0.02 | 0.14 | 0.04 |
| **Speech-Only Pipeline** | 100.00% | 1.00 | 1.00 | 1.00 |
| **Multimodal Fusion Pipeline** | 96.34% | 0.97 | 0.96 | 0.96 |

#### Experimental Insights

1. **Text-only performance collapsed** because TESS text transcripts are highly uniform. With content such as *“Say the word [X]”*, there is almost no lexical variance to distinguish one emotion from another.
2. **Speech-only performance reached 100%** due to the clean studio recordings and distinctive acoustic emotion cues captured by the BiLSTM.
3. **Multimodal fusion reached 96.34%**, showing that text can introduce noise when audio is already high quality. The fusion model still learned to weight speech features more heavily while using textual context where helpful.

---

### Part C: Analysis

#### 1. Class-Specific Behavior

* **Easiest emotions:** Angry, disgust, fear, neutral, and sad were well separated by acoustic features. Neutral and sad are lower-arousal and more stable, while angry and disgust exhibit strong intensity and sharp attacks.
* **Hardest emotions:** Surprise and happy were more difficult to distinguish. Both show high arousal, fast speech, and elevated pitch, which led to confusion in the fusion model.

#### 2. Real-World Value of Fusion

Even though speech-only performance is excellent on clean data, multimodal fusion is valuable in noisy or real-world conditions. If audio quality degrades, text can provide semantic grounding and improve robustness.

#### 3. Failure Cases

1. **High-arousal similarity:** Surprise and happy often appear acoustically similar, causing misclassification.
2. **Feature truncation:** Long audio inputs truncated to `max_pad_len=100` may lose trailing features and degrade accuracy.
3. **Uniform text signals:** Identical text inputs for different labels reduce the usefulness of the text branch.

---

## 3. High-Dimensional Cluster Visualizations (t-SNE)

The following plots are stored in `results/plots/`:

### A. Text Feature Space

The text branch struggles to separate emotions because transcripts are nearly identical across classes.

### B. Speech Feature Space

The speech branch produces well-separated emotion clusters on clean studio audio.

### C. Multimodal Feature Space

The fusion model retains strong clustering but shows some overlap among high-energy states like happy and surprise.

---

## 4. Installation and Setup

### Environment Installation

Ensure Python 3.10+ is installed, then install dependencies:

```bash
pip install -r requirements.txt
```

### Run Training Pipelines

```bash
python models/text_pipeline/train.py
python models/speech_pipeline/train.py
python models/fusion_pipeline/train.py
```

### Generate Metrics and Embeddings

```bash
python models/text_pipeline/test.py
python models/speech_pipeline/test.py
python models/fusion_pipeline/test.py
```
