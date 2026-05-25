import os
import pickle
import kagglehub
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import librosa
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, DistilBertModel
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --- Configuration ---
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 2e-5 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_SAVE_DIR = "../models/fusion_pipeline/"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# --- Automated TESS Dataset Parser ---
def parse_tess_dataset(dataset_path):
    data = []
    print("Parsing directory structure and building transcript targets...")
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.endswith('.wav'):
                file_path = os.path.abspath(os.path.join(root, file))
                folder_name = os.path.basename(root).lower()

                name_parts = file.replace('.wav', '').split('_')
                if len(name_parts) >= 3:
                    word = name_parts[1]
                    emotion = name_parts[2].lower()
                else:
                    word = file.split('_')[1] if len(file.split('_')) > 1 else "unknown"
                    emotion = folder_name.split('_')[-1]

                if emotion in ['ps', 'surprise', 'pleasant_surprise', 'pleasant_surprised']:
                    emotion = 'surprise'
                elif emotion in ['fearful']:
                    emotion = 'fear'

                transcript = f"Say the word {word}"
                data.append({
                    'audio_path': file_path,
                    'transcript': transcript,
                    'emotion': emotion
                })

    df = pd.DataFrame(data)
    print(f"Successfully compiled {len(df)} synced text/audio samples.")
    return df

# --- Audio Feature Extractor ---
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

# --- Unified Dataset Loader ---
class TESSMultimodalDataset(Dataset):
    def __init__(self, texts, audio_paths, labels, tokenizer, max_len=32):
        self.texts = texts
        self.audio_paths = audio_paths
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        
        audio_features = extract_mfcc(self.audio_paths[item])
        if audio_features is None:
            audio_features = np.zeros((100, 40))

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'speech_features': torch.tensor(audio_features, dtype=torch.float32),
            'labels': torch.tensor(self.labels[item], dtype=torch.long)
        }

# --- Multimodal Structural Components ---
class SpeechTemporalBranch(nn.Module):
    def __init__(self, input_dim=40, hidden_dim=128):
        super(SpeechTemporalBranch, self).__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=2, batch_first=True, bidirectional=True)

    def forward(self, x):
        lstm_out, (hn, cn) = self.lstm(x)
        hidden = torch.cat((hn[-2,:,:], hn[-1,:,:]), dim=1)
        return hidden 

class MultimodalFusionModel(nn.Module):
    def __init__(self, num_classes=7):
        super(MultimodalFusionModel, self).__init__()
        self.text_branch = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.speech_branch = SpeechTemporalBranch(input_dim=40, hidden_dim=128)
        
        self.fusion_classifier = nn.Sequential(
            nn.Linear(768 + 256, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, input_ids, attention_mask, speech_features):
        text_outputs = self.text_branch(input_ids=input_ids, attention_mask=attention_mask)
        text_embeddings = text_outputs.last_hidden_state[:, 0, :] 

        speech_embeddings = self.speech_branch(speech_features)
        multimodal_features = torch.cat((text_embeddings, speech_embeddings), dim=1)
        
        logits = self.fusion_classifier(multimodal_features)
        return logits

def train():
    print("Verifying pristine TESS dataset source files...")
    dataset_path = kagglehub.dataset_download("ejlok1/toronto-emotional-speech-set-tess")
    
    df = parse_tess_dataset(dataset_path)

    le = LabelEncoder()
    df['encoded_label'] = le.fit_transform(df['emotion'])
    num_classes = len(le.classes_)

    with open(os.path.join(MODEL_SAVE_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)

    df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['encoded_label'])
    
    df_train.to_csv("../train_data.csv", index=False)
    df_test.to_csv("../test_data.csv", index=False)
    print("Cached split CSV configurations to local storage.")

    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    train_dataset = TESSMultimodalDataset(df_train['transcript'].to_numpy(), df_train['audio_path'].to_numpy(), df_train['encoded_label'].to_numpy(), tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = MultimodalFusionModel(num_classes=num_classes).to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    print(f"\nCommencing Multimodal Training Routine on: {DEVICE}...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct = 0, 0
        
        for batch in train_loader:
            optimizer.zero_grad()
            
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            speech_features = batch['speech_features'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            logits = model(input_ids, attention_mask, speech_features)
            loss = criterion(logits, labels)
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            correct += torch.sum(preds == labels).item()

            loss.backward()
            optimizer.step()

        acc = correct / len(train_dataset)
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {total_loss/len(train_loader):.4f} | Accuracy: {acc:.4f}")

    torch.save(model.state_dict(), os.path.join(MODEL_SAVE_DIR, "multimodal_network.pth"))
    print(f"Saved completed checkpoint weights to: {MODEL_SAVE_DIR}")

if __name__ == "__main__":
    train()