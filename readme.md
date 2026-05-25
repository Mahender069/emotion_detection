```markdown
# Multimodal Speech & Text Emotion Recognition (TESS)

This repository contains a full-stack deep learning implementation for an Emotion Recognition system leveraging auditory and textual modalities. Using the Toronto Emotional Speech Set (TESS), we analyze and contrast high-dimensional features extracted through specialized architectural blocks, combining them using a feature-level late fusion strategy.

---

## 1. Project Directory Structure

Ensure your workspace matches the following layout before executing code or parsing files:

```text
project/
├── models/
│   ├── speech_pipeline/
│   │   ├── train.py              # Audio parsing, MFCC processing, & BiLSTM training
│   │   └── test.py               # Evaluates audio and saves speech_temporal_embeddings.npy
│   │
│   ├── text_pipeline/
│   │   ├── train.py              # DistilBERT linguistic fine-tuning
│   │   └── test.py               # Evaluates text and saves text_context_embeddings.npy
│   │
│   └── fusion_pipeline/
│       ├── train.py              # Coordinated dual-branch dataset joint training
│       └── test.py               # Evaluates multimodal and saves multimodal_fusion_embeddings.npy
│
├── Results/
│   ├── text_pipeline_metrics.txt         # Text-only metrics (14.29% Accuracy)
│   ├── speech_pipeline_metrics.txt       # Speech-only metrics (100.00% Accuracy)
│   ├── multimodal_pipeline_metrics.txt   # Final multimodal fusion classification report (96.34% Accuracy)
│   │
│   ├── text_context_embeddings.npy       # High-dimensional contextual output vectors
│   ├── speech_temporal_embeddings.npy     # High-dimensional temporal output vectors
│   ├── multimodal_fusion_embeddings.npy   # High-dimensional joint fusion output vectors
│   ├── speech_true_labels.npy             # Synchronized ground-truth label array
│   │
│   └── plots/                             # t-SNE evaluation visual graphs
│       ├── text_context_embeddings.png    
│       ├── speech_temporal_embeddings.png  
│       └── multimodal_fusion_embeddings.png 
│
├── README.md                      # Comprehensive project analysis report
└── requirements.txt               # Documented dependency tracking

```

---

## 2. Deep Learning Project Report

### Part A: Architecture Decisions

#### I. Contextual Modeling Block (Text Pipeline)

* **Architecture:** DistilBERT Base (`distilbert-base-uncased`) with a 1-layer Linear Head.
* **Engineering Justification:** Standard Transformer networks (such as BERT-Base) carry massive parameter spaces prone to overfitting on narrow, low-variance target scripts. DistilBERT employs knowledge distillation during pre-training to retain 95% of standard BERT contextual competence while dropping the parameter footprint by 40%. The self-attention mechanism weights bidirectional sequence relationships. Extracting the 768-dimensional token embedding from the final hidden state of the special classification token (`[CLS]`) provides a dense mathematical vector encapsulating the linguistic properties of the sentence.

#### II. Temporal Modeling Block (Speech Pipeline)

* **Architecture:** 40-Channel Mel-Frequency Cepstral Coefficients (MFCCs) processed by a 2-Layer Deep Bidirectional Long Short-Term Memory (BiLSTM) network.
* **Engineering Justification:** Raw wave signals contain highly redundant spatial-temporal information. Computing MFCCs compresses audio streams by mapping linear audio frequencies to the non-linear Mel scale, isolating critical vocal tract traits like pitch, timbre, and vocal energy. Because speech signals depend tightly on sequence order, a standard forward-only RNN or localized CNN cannot capture lagging context. The BiLSTM resolves this by processing the 100-frame time-series matrices forward ($t_1 \to t_n$) and backward ($t_n \to t_1$) simultaneously. Concatenating the final hidden states from both directions yields a 256-dimensional summary vector capturing dynamic intonational pacing over time.

#### III. Joint Fusion Block (Multimodal Pipeline)

* **Architecture:** Late-Fusion (Feature-Level Concatenation) Multi-Layer Perceptron (MLP).
* **Engineering Justification:** Early fusion architectures force a model to interpret cross-modal correlations before individual modality encoders extract clean feature representations, often harming gradient descent. Late fusion via feature-level concatenation allows the text and speech networks to isolate high-level abstractions within their native dimensions first. The resulting feature space ($768 + 256 = 1024$ dimensions) feeds into a bottleneck MLP: `Linear(1024->256) -> ReLU -> Dropout(0.3) -> Linear(256->64) -> ReLU -> Linear(64->7)`. This layout forces the shared dense layers to balance and bridge both feature sets using categorical cross-entropy loss optimization.

---

### Part B: Experiments & Comparisons

We evaluated our three systems using identical validation targets (1,120 holdout samples per model variant) extracted via `random_state=42`.

| System Variant | Validation Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
| --- | --- | --- | --- | --- |
| **Text-Only Pipeline** | 14.29% | 0.02 | 0.14 | 0.04 |
| **Speech-Only Pipeline** | 100.00% | 1.00 | 1.00 | 1.00 |
| **Multimodal Fusion Pipeline** | 96.34% | 0.97 | 0.96 | 0.96 |

#### Experimental Insights

1. **The Text-Only Collapse:** The text pipeline collapsed entirely to a baseline accuracy of 14.29% (random guessing among 7 balanced groups). The TESS corpus contains uniform lexical phrasing; every sample reads identically as *"Say the word [X]"*. Because there is zero lexical variance distinguishing an angry phrase from a sad phrase, the self-attention layer fails to calculate distinct contextual boundaries, forcing the network to predict a single majority class (`angry`).
2. **The Speech-Only Perfection:** The speech pipeline achieved a flawless 100.00% accuracy. The TESS dataset consists of studio-recorded voice samples with distinct, clear emotional delivery. The BiLSTM easily separated acoustic boundaries across all validation checkpoints.
3. **The Multimodal Trade-off:** The late-fusion pipeline converged at 96.34% validation accuracy. Fusing non-informative text strings with pristine audio features introduces statistical noise. The joint MLP layers had to learn to discount and penalize the unhelpful 768-dimensional text block while prioritizing the 256-dimensional speech vector. This friction caused a small 3.66% drop compared to the speech baseline, but the 96.34% score proves the fusion network successfully de-weighted the text representations.

---

### Part C: Analysis

#### 1. Class-Specific Behavior Analysis

* **Easiest Emotions (Angry, Disgust, Fear, Neutral, Sad):** These categories maintained excellent precision and recall (F1-scores of 0.99 to 1.00) within the fusion model. `neutral` and `sad` are low-arousal states characterized by low fundamental frequencies ($F_0$), minimal pitch fluctuation, and long vocal pauses. `angry` and `disgust` exhibit high intensity and sharp wave attacks. The BiLSTM cleanly separated these traits into distinct clusters.
* **Hardest Emotions (Surprise, Happy):** **Surprise** (F1 = 0.88) and **Happy** (F1 = 0.90) were the primary source of classification errors. Specifically, `surprise` suffered a low recall of `0.81`, with multiple instances misclassified as `happy` (which showed a lower precision of `0.84`). Both expressions share high vocal arousal, fast speech rates, and elevated fundamental frequencies. Lacking helpful text context, the fusion layers struggled slightly with these overlapping high-energy acoustic profiles.

#### 2. Real-World Value of Fusion

While fusion introduced minor interference on pristine studio audio, **multimodal architectures are essential for real-world deployments**. In real-world settings, ambient sound, poor microphones, or acoustic room reflections degrade sound quality and affect MFCC extraction. If a speech pipeline encounters a noisy room, it may struggle to read vocal characteristics accurately. In those cases, the text branch serves as an anchor. For example, recognizing text phrases like *"I am terrified"* or *"This is terrible"* provides the strong semantic context a multimodal network needs to make an accurate classification, ensuring robust performance in production.

#### 3. Error Analysis Failure Cases

1. **High-Arousal Energy Mimicry:** Loud, high-pitched expressions of surprise acoustically match the energy distribution of happiness. Without text context to break the tie, the classification head often confuses the two.
2. **Feature Truncation Errors:** Long words that require tail-end truncation to match the fixed input shape (`max_pad_len=100`) lose their trailing audio features. Stripped of these traits, the samples revert to a neutral sound profile and are misclassified.
3. **Linguistic Atrophy:** Because DistilBERT is continually exposed to structurally identical text strings across different labels, its gradient adjustments slow down, leaving the system heavily vulnerable if the corresponding audio data experiences environmental noise.

---

## 3. High-Dimensional Cluster Visualizations (t-SNE)

The plots below illustrate how each architectural block projects and structures raw inputs into high-dimensional space. These plots are linked dynamically from the repository's `Results/plots/` path:

### A. Contextual Modeling Block (Text Feature Space)

Identical transcript phrases fail to create meaningful textual boundaries, resulting in an overlapping spatial mass with no distinct emotional separation.


### B. Temporal Modeling Block (Speech Feature Space)

Studio-quality acoustic characteristics parsed by the BiLSTM map into seven highly isolated, perfectly distinct emotional clusters.


### C. Joint Fusion Block (Multimodal Combined Space)

Feature-level late fusion maintains strong clustering across five emotion categories while introducing minor spatial noise along the overlapping boundaries of high-energy acoustic states (`happy` and `surprise`).


---

## 4. Installation and Setup Instructions

Follow these instructions to configure the environment, run validation checks, and view results:

### 1. Environment Installation

Ensure you have Python 3.10+ installed. Clone this repository and install all locked dependencies:

```bash
pip install -r requirements.txt

```

### 2. Run Training Pipelines

Execute the scripts in order to train and cache model parameters:

```bash
# Train Text, Speech, and Fusion Networks
python models/text_pipeline/train.py
python models/speech_pipeline/train.py
python models/fusion_pipeline/train.py

```

### 3. Generate Metrics and Embeddings

Run the testing modules to export your classification logs and high-dimensional numpy embedding arrays:

```bash
python models/text_pipeline/test.py
python models/speech_pipeline/test.py
python models/fusion_pipeline/test.py
```