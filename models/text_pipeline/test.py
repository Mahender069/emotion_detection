import os
import pickle
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from sklearn.metrics import classification_report, accuracy_score

# --- Configuration ---
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "../models/text_model/"
TEST_DATA_PATH = "../test_data.csv"
RESULTS_DIR = "../Results/"

# --- PyTorch Dataset Setup (Self-Contained for Notebooks) ---
class TESSTextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=32):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def test():
    if not os.path.exists(TEST_DATA_PATH):
        raise FileNotFoundError("Holdout data file not found. Please execute the training script first.")

    # 1. Load Split and Encoders
    df_test = pd.read_csv(TEST_DATA_PATH)
    texts = df_test['transcript'].to_numpy()
    true_labels = df_test['encoded_label'].to_numpy()

    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)

    # 2. Restore State Parameters
    print("Restoring optimized text pipeline architectures...")
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_DIR)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
    model.eval()

    # 3. Setup Processing Pipe
    test_dataset = TESSTextDataset(texts, true_labels, tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    predictions = []
    learned_context_embeddings = []

    # 4. Evaluation & Context Extraction Loop
    print("Processing evaluations and extracting deep contextual features...")
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)

            # Pass through model extracting full hidden states for analysis
            outputs = model(input_ids, attention_mask=attention_mask, output_hidden_states=True)
            logits = outputs.logits

            # Extract last layer hidden state context of the [CLS] token mapping
            cls_layer_rep = outputs.hidden_states[-1][:, 0, :].cpu().numpy()
            learned_context_embeddings.append(cls_layer_rep)

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            predictions.extend(preds)

    # 5. Save Context Embeddings for Report Cluster Plot Visualizations
    context_features = np.vstack(learned_context_embeddings)
    np.save(os.path.join(RESULTS_DIR, "text_context_embeddings.npy"), context_features)
    np.save(os.path.join(RESULTS_DIR, "text_true_labels.npy"), true_labels)
    print(f"Saved contextual representations to {RESULTS_DIR} for cluster visualization analysis.")

    # 6. Report Structural Print-out
    accuracy = accuracy_score(true_labels, predictions)
    report = classification_report(true_labels, predictions, target_names=le.classes_)

    print(f"\n================ TEXT MODEL PIPELINE PERFORMANCE ================")
    print(f"Overall Evaluation Accuracy Score: {accuracy:.4f}")
    print("\nDetailed Categorical Breakdowns:")
    print(report)
    print(f"================================================================")

    # Save text pipeline accuracy matrix out to Results directory
    with open(os.path.join(RESULTS_DIR, "text_pipeline_metrics.txt"), "w") as f:
        f.write(f"Accuracy: {accuracy:.4f}\n\nClassification Report:\n{report}")

if __name__ == "__main__":
    test()