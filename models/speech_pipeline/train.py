import os
import pickle
import kagglehub
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import librosa
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --- Configuration ---
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_SAVE_DIR = "../models/speech_model/"
RESULTS_DIR = "../Results/"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- Automated TESS Dataset Parser ---
def parse_tess_dataset(dataset_path):
    data = []
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.endswith('.wav'):
                file_path = os.path.abspath(os.path.join(root, file))
                folder_name = os.path.basename(root).lower()

                name_parts = file.replace('.wav', '').split('_')
                if len(name_parts) >= 3:
                    emotion = name_parts[2].lower()
                else:
                    emotion = folder_name.split('_')[-1]

                # Normalize labels to match text pipeline exactly
                if emotion in ['ps', 'surprise', 'pleasant_surprise', 'pleasant_surprised']:
                    emotion = 'surprise'
                elif emotion in ['fearful']:
                    emotion = 'fear'

                data.append({
                    'audio_path': file_path,
                    'emotion': emotion
                })

    df = pd.DataFrame(data)
    print(f"Successfully compiled {len(df)} samples from TESS dataset.")
    return df

# --- Audio Processor ---
def extract_mfcc(file_path, max_pad_len=100):
    try:
        audio, sample_rate = librosa.load(file_path, sr=22050)
        audio_trimmed, _ = librosa.effects.trim(audio, top_db=20)
        mfccs = librosa.feature.mfcc(y=audio_trimmed, sr=sample_rate, n_mfcc=40)

        if mfccs.shape[1] > max_pad_len:
            mfccs = mfccs[:, :max_pad_len]
        else:
            pad_width = max_pad_len - mfccs.shape[1]
            mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')

        return mfccs.T
    except Exception as e:
        return None

# --- PyTorch Dataset Setup ---
class TESSAudioDataset(Dataset):
    def __init__(self, audio_paths, labels):
        self.audio_paths = audio_paths
        self.labels = labels

    def __len__(self):
        return len(self.audio_paths)

    def __getitem__(self, item):
        features = extract_mfcc(self.audio_paths[item])
        # Graceful error handling fallback if audio file gets corrupted
        if features is None:
            features = np.zeros((100, 40))
        return {
            'features': torch.tensor(features, dtype=torch.float32),
            'labels': torch.tensor(self.labels[item], dtype=torch.long)
        }

# --- Temporal Architecture ---
class SpeechTemporalModel(nn.Module):
    def __init__(self, input_dim=40, hidden_dim=128, num_classes=7):
        super(SpeechTemporalModel, self).__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=2, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        lstm_out, (hn, cn) = self.lstm(x)
        hidden = torch.cat((hn[-2,:,:], hn[-1,:,:]), dim=1)
        logits = self.classifier(hidden)
        return logits, hidden

def train():
    # 1. Acquire Data via KaggleHub
    print("Downloading/Verifying TESS Dataset via kagglehub...")
    path = kagglehub.dataset_download("ejlok1/toronto-emotional-speech-set-tess")
    print("Path to dataset files:", path)

    # Parse directory into structural dataframe
    df = parse_tess_dataset(path)

    # 2. Encode Labels and Save Encoder mapping
    le = LabelEncoder()
    df['encoded_label'] = le.fit_transform(df['emotion'])
    num_classes = len(le.classes_)

    with open(os.path.join(MODEL_SAVE_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)

    # 3. Create Reproducible Train/Test Splits
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['encoded_label'])

    # Save splits to root directory
    df_train.to_csv("../train_data.csv", index=False)
    df_test.to_csv("../test_data.csv", index=False)
    print("Saved train_data.csv and test_data.csv splits cleanly.")

    # 4. Initialize Architecture Components
    model = SpeechTemporalModel(num_classes=num_classes).to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    # 5. DataLoaders Setup
    train_dataset = TESSAudioDataset(df_train['audio_path'].to_numpy(), df_train['encoded_label'].to_numpy())
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 6. Training Routine
    print(f"\nStarting BiLSTM Temporal Training on {DEVICE}...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct = 0, 0

        for batch in train_loader:
            optimizer.zero_grad()
            features, labels = batch['features'].to(DEVICE), batch['labels'].to(DEVICE)

            logits, _ = model(features)
            loss = criterion(logits, labels)
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            correct += torch.sum(preds == labels).item()

            loss.backward()
            optimizer.step()

        acc = correct / len(train_dataset)
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {total_loss/len(train_loader):.4f} | Acc: {acc:.4f}")

    # 7. Persist Weights
    torch.save(model.state_dict(), os.path.join(MODEL_SAVE_DIR, "speech_temporal_model.pth"))
    print(f"Model successfully optimized and saved to {MODEL_SAVE_DIR}")

if __name__ == "__main__":
    train()