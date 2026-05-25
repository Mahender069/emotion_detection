import os
import pickle
import kagglehub
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import librosa
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split

# --- Configuration ---
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "../models/speech_model/speech_temporal_model.pth"
RESULTS_DIR = "../Results/"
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

                if emotion in ['ps', 'surprise', 'pleasant_surprise', 'pleasant_surprised']:
                    emotion = 'surprise'
                elif emotion in ['fearful']:
                    emotion = 'fear'

                data.append({
                    'audio_path': file_path,
                    'emotion': emotion
                })
    return pd.DataFrame(data)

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

# --- Dataset Setup ---
class TESSAudioDataset(Dataset):
    def __init__(self, audio_paths, labels):
        self.audio_paths = audio_paths
        self.labels = labels

    def __len__(self):
        return len(self.audio_paths)

    def __getitem__(self, item):
        features = extract_mfcc(self.audio_paths[item])
        if features is None:
            features = np.zeros((100, 40))
        return {
            'features': torch.tensor(features, dtype=torch.float32),
            'labels': torch.tensor(self.labels[item], dtype=torch.long)
        }

# --- Model Structure ---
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

def test():
    # 1. Acquire Data via KaggleHub
    print("Downloading/Verifying TESS Dataset via kagglehub...")
    path = kagglehub.dataset_download("ejlok1/toronto-emotional-speech-set-tess")

    df = parse_tess_dataset(path)

    # 2. Re-load LabelEncoder from the saved location
    with open("../models/speech_model/label_encoder.pkl", "rb") as f:
        le = pickle.load(f)

    df['encoded_label'] = le.transform(df['emotion'])
    num_classes = len(le.classes_)

    # Recreate the exact same test split using the random state seed
    _, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['encoded_label'])

    # 3. Restore Model Weights
    print("Restoring Speech Temporal Model weights...")
    model = SpeechTemporalModel(num_classes=num_classes).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    test_dataset = TESSAudioDataset(df_test['audio_path'].to_numpy(), df_test['encoded_label'].to_numpy())
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    predictions = []
    true_labels = []
    learned_temporal_embeddings = []

    # 4. Evaluation Loop
    print("Extracting acoustic features and running final testing metrics...")
    with torch.no_grad():
        for batch in test_loader:
            features = batch['features'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            logits, hidden_state = model(features)

            learned_temporal_embeddings.append(hidden_state.cpu().numpy())
            preds = torch.argmax(logits, dim=1).cpu().numpy()

            predictions.extend(preds)
            true_labels.extend(labels.cpu().numpy())

    # =========================================================================
    # 5. SAVE ALL PIPELINE ARTIFACTS FOR REPORTING (Matches Text Pipeline Structure)
    # =========================================================================

    # Save raw 256-dim temporal representations for clustering visualization plots
    temporal_features = np.vstack(learned_temporal_embeddings)
    np.save(os.path.join(RESULTS_DIR, "speech_temporal_embeddings.npy"), temporal_features)
    np.save(os.path.join(RESULTS_DIR, "speech_true_labels.npy"), np.array(true_labels))

    # Convert numeric predictions back to string labels for the final table summary
    string_true_labels = le.inverse_transform(true_labels)
    string_predictions = le.inverse_transform(predictions)

    # Compile evaluation dataframe
    df_results = pd.DataFrame({
        'audio_path': df_test['audio_path'].values,
        'true_emotion': string_true_labels,
        'predicted_emotion': string_predictions,
        'is_correct': string_true_labels == string_predictions
    })

    # Save test prediction breakdown table to CSV
    results_csv_path = os.path.join(RESULTS_DIR, "speech_pipeline_predictions.csv")
    df_results.to_csv(results_csv_path, index=False)
    print(f"Prediction Breakdown CSV successfully saved to: {results_csv_path}")

    # Generate classical performance summary strings
    accuracy = accuracy_score(true_labels, predictions)
    report = classification_report(true_labels, predictions, target_names=le.classes_)

    # Save performance summary report to a structured text file
    metrics_txt_path = os.path.join(RESULTS_DIR, "speech_pipeline_metrics.txt")
    with open(metrics_txt_path, "w") as f:
        f.write("===================================================================\n")
        f.write("                  SPEECH PIPELINE FINAL METRICS LOG                \n")
        f.write("===================================================================\n")
        f.write(f"Overall Model Test Accuracy: {accuracy:.4f}\n\n")
        f.write("Categorical Performance Breakdown:\n")
        f.write(report)
        f.write("===================================================================\n")
    print(f"Metrics text report successfully written to: {metrics_txt_path}")

    # Print out terminal verification
    print(f"\n================ SPEECH MODEL PIPELINE PERFORMANCE ================")
    print(f"Overall Evaluation Accuracy Score: {accuracy:.4f}")
    print("\nDetailed Categorical Breakdowns:")
    print(report)
    print(f"===================================================================")

if __name__ == "__main__":
    test()