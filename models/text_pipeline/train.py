import os
import pickle
import kagglehub
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --- Configuration ---
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_SAVE_DIR = "../models/text_model/"
RESULTS_DIR = "../Results/"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- Automated TESS Dataset Parser ---
def parse_tess_dataset(dataset_path):
    data = []
    # Walk through the kagglehub download directory
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.endswith('.wav'):
                file_path = os.path.abspath(os.path.join(root, file))

                # Fallback: parse emotion from folder name if filename parsing has an anomaly
                folder_name = os.path.basename(root).lower()

                # Standard parsing from TESS filename (e.g., OAF_back_angry.wav)
                name_parts = file.replace('.wav', '').split('_')
                if len(name_parts) >= 3:
                    word = name_parts[1]
                    emotion = name_parts[2].lower()
                else:
                    # Alternative fallback mapping from folder structural traits
                    word = file.split('_')[1] if len(file.split('_')) > 1 else "unknown"
                    emotion = folder_name.split('_')[-1]

                # Normalize labels to match across datasets
                if emotion in ['ps', 'surprise', 'pleasant_surprise', 'pleasant_surprised']:
                    emotion = 'surprise'
                elif emotion in ['fearful']:
                    emotion = 'fear'

                # Construct the actual transcript spoken in the TESS audio dataset
                transcript = f"Say the word {word}"

                data.append({
                    'audio_path': file_path,
                    'transcript': transcript,
                    'emotion': emotion
                })

    df = pd.DataFrame(data)
    print(f"Successfully compiled {len(df)} samples from TESS dataset.")
    return df

# --- PyTorch Dataset Setup ---
# --- PyTorch Dataset Setup ---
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

        # Modern Hugging Face tokenization (Direct Call)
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

def train():
    # 1. Acquire Data via KaggleHub
    print("Downloading/Verifying TESS Dataset via kagglehub...")
    dataset_path = kagglehub.dataset_download("ejlok1/toronto-emotional-speech-set-tess")
    print("Path to dataset files:", dataset_path)

    # Parse directory into structural dataframe
    df = parse_tess_dataset(dataset_path)

    # 2. Encode Labels and Save Encoder mapping for downstream pipelines
    le = LabelEncoder()
    df['encoded_label'] = le.fit_transform(df['emotion'])
    num_labels = len(le.classes_)

    with open(os.path.join(MODEL_SAVE_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)

    # 3. Create Reproducible Train/Test Splits
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['encoded_label'])

    # Save splits to root directory so speech_pipeline and fusion_pipeline sync perfectly
    df_train.to_csv("../train_data.csv", index=False)
    df_test.to_csv("../test_data.csv", index=False)
    print("Saved train_data.csv and test_data.csv splits cleanly.")

    # 4. Initialize Architecture Components
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    model = DistilBertForSequenceClassification.from_pretrained(
        'distilbert-base-uncased',
        num_labels=num_labels
    ).to(DEVICE)

    # 5. DataLoaders Setup
    train_dataset = TESSTextDataset(df_train['transcript'].to_numpy(), df_train['encoded_label'].to_numpy(), tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 6. Training Routine
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    print(f"\nStarting DistilBERT Training on {DEVICE}...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()

            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()

            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {total_loss/len(train_loader):.4f}")

    # 7. Persist Weights
    model.save_pretrained(MODEL_SAVE_DIR)
    tokenizer.save_pretrained(MODEL_SAVE_DIR)
    print(f"Model successfully optimized and saved to {MODEL_SAVE_DIR}")

if __name__ == "__main__":
    train()