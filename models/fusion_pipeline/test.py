import os
import pickle
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import librosa
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, DistilBertModel
from sklearn.metrics import classification_report, accuracy_score

# --- Configuration ---
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEST_DATA_PATH = "../test_data.csv"
MODEL_SAVE_DIR = "../models/fusion_pipeline/"
RESULTS_DIR = "../Results/"
os.makedirs(RESULTS_DIR, exist_ok=True)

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

# --- Architecture Blocks ---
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
        return self.fusion_classifier(multimodal_features)

def test():
    print("Reading validation holdout configuration targets...")
    df_test = pd.read_csv(TEST_DATA_PATH)
    
    with open(os.path.join(MODEL_SAVE_DIR, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    num_classes = len(le.classes_)

    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    test_dataset = TESSMultimodalDataset(df_test['transcript'].to_numpy(), df_test['audio_path'].to_numpy(), df_test['encoded_label'].to_numpy(), tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print("Restoring optimized Multimodal weights checkpoint...")
    model = MultimodalFusionModel(num_classes=num_classes).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(MODEL_SAVE_DIR, "multimodal_network.pth"), map_location=DEVICE))
    model.eval()

    predictions, true_labels = [], []
    fusion_embeddings_list = []

    print("Extracting synchronous features and running testing metrics evaluation...")
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            speech_features = batch['speech_features'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            # Extract the raw 1024-dimensional combined representation from the Fusion Block
            text_outputs = model.text_branch(input_ids=input_ids, attention_mask=attention_mask)
            text_embeddings = text_outputs.last_hidden_state[:, 0, :] 
            speech_embeddings = model.speech_branch(speech_features)
            multimodal_features = torch.cat((text_embeddings, speech_embeddings), dim=1)
            
            # Cache representations for the t-SNE plot deliverables
            fusion_embeddings_list.append(multimodal_features.cpu().numpy())

            # Complete forward pass
            logits = model.fusion_classifier(multimodal_features)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            predictions.extend(preds)
            true_labels.extend(labels.cpu().numpy())

    # Save the learned representations from the Fusion block
    np.save(os.path.join(RESULTS_DIR, "multimodal_fusion_embeddings.npy"), np.vstack(fusion_embeddings_list))
    print("Successfully generated and saved multimodal_fusion_embeddings.npy to Results/")

    # Generate Performance metrics
    accuracy = accuracy_score(true_labels, predictions)
    report = classification_report(true_labels, predictions, target_names=le.classes_)
    
    print(f"\n================ MULTIMODAL PIPELINE METRICS ================")
    print(f"Overall Evaluation Accuracy: {accuracy:.4f}")
    print("\nCategorical Breakdown Metrics:")
    print(report)
    print(f"===============================================================")

    metrics_path = os.path.join(RESULTS_DIR, "multimodal_pipeline_metrics.txt")
    with open(metrics_path, "w") as f:
        f.write(f"Overall Test Accuracy: {accuracy:.4f}\n\nClassification Summary:\n{report}")
    print(f"Metrics text log file exported to: {metrics_path}")

if __name__ == "__main__":
    test()