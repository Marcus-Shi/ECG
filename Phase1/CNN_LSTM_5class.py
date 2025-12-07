import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from scipy.signal import find_peaks, savgol_filter, firwin, convolve, medfilt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Hyperparameters
FS = 100
BS = 64
LR = 0.001
EPOCHS = 50
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = r"/home/ik2200-2025-g3/datasets/npy_multiclass"

# Signal processing
def preprocess(x):
    if x.shape[0] != 12: x = x.T
    for i in range(12):
        base = medfilt(medfilt(x[i], 21), 61)
        x[i] -= base
    taps = firwin(101, 35, fs=FS, window='hamming')
    x = convolve(x, taps[None, :], mode='same')
    mu = np.mean(x, axis=1, keepdims=True)
    std = np.std(x, axis=1, keepdims=True) + 1e-6
    return (x - mu) / std

# Segmentation
def get_segments(x):
    target_n = 8
    seg_len = 80
    half = 40
    ref = savgol_filter(x[0], 11, 2)
    peaks = []
    for thres in [0.3, 0.15, 0.05]:
        peaks, _ = find_peaks(ref, prominence=thres, distance=30, width=5)
        if len(peaks) >= target_n: break
    if len(peaks) < target_n:
        grid = np.linspace(half, x.shape[1] - half - 1, target_n, dtype=int)
        peaks = np.concatenate([peaks, grid])
    centers = np.sort(np.unique(peaks).astype(int))[:target_n]
    if len(centers) < target_n:
        centers = np.pad(centers, (0, target_n - len(centers)), 'edge')
    out = np.zeros((12, target_n * seg_len), dtype=np.float32)
    ptr = 0
    for c in centers:
        s, e = c - half, c + half
        s_idx, e_idx = max(0, s), min(x.shape[1], e)
        seg = x[:, s_idx:e_idx]
        pl, pr = max(0, -s), max(0, e - x.shape[1])
        if pl > 0 or pr > 0: seg = np.pad(seg, ((0,0), (pl, pr)))
        out[:, ptr:ptr+seg_len] = seg
        ptr += seg_len
    return out

class ECGDataset(Dataset):
    def __init__(self, x_path, y_path):
        self.x = np.load(x_path)
        y = np.load(y_path)
        if y.ndim == 2: y = np.argmax(y, axis=1)
        self.y = torch.tensor(y).long()
    def __len__(self): return len(self.y)
    def __getitem__(self, idx):
        return torch.from_numpy(get_segments(preprocess(self.x[idx]))), self.y[idx]

# CNN-LSTM Model
class CNN_LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(12, 54, 15, padding=7), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.2), 
            
            nn.Conv1d(54, 54, 11, padding=5), nn.ReLU(),
            nn.MaxPool1d(3), nn.Dropout(0.2), 
            
            nn.Conv1d(54, 54, 13, padding=6), nn.ReLU(),
            nn.MaxPool1d(3), nn.Dropout(0.2), 
        )
        self.lstm = nn.LSTM(54, 100, num_layers=3, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(100, 5)

    def forward(self, x):
        x = self.cnn(x)
        x = x.permute(0, 2, 1) # (B, 35, 54)
        out, (hn, cn) = self.lstm(x)
        return self.fc(hn[-1])

if __name__ == "__main__":
    train_loader = DataLoader(ECGDataset(f"{DATA_ROOT}/X_train.npy", f"{DATA_ROOT}/y_train.npy"), batch_size=BS, shuffle=True, num_workers=4)
    val_loader   = DataLoader(ECGDataset(f"{DATA_ROOT}/X_val.npy",   f"{DATA_ROOT}/y_val.npy"),   batch_size=BS, shuffle=False, num_workers=4)
    test_loader  = DataLoader(ECGDataset(f"{DATA_ROOT}/X_test.npy",  f"{DATA_ROOT}/y_test.npy"),  batch_size=BS, shuffle=False, num_workers=4)

    model = CNN_LSTM().to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_loss = 1e9
    patience = 3
    no_improve = 0
    
    print("Start training CNN-LSTM (5-class)...")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(y)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss, correct = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                val_loss += loss_fn(out, y).item() * len(y)
                correct += (out.argmax(1) == y).sum().item()
        val_loss /= len(val_loader.dataset)
        acc = correct / len(val_loader.dataset)

        print(f"Ep {epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Acc: {acc:.3f}")

        if val_loss < best_loss:
            best_loss = val_loss
            no_improve = 0
            torch.save(model.state_dict(), "best_cnn_lstm_5class.pth")
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stopping!")
                break

    print("\nTesting...")
    model.load_state_dict(torch.load("best_cnn_lstm_5class.pth"))
    model.eval()
    
    preds, targets = [], []
    with torch.no_grad():
        for x, y in test_loader:
            preds.append(model(x.to(DEVICE)).argmax(1).cpu())
            targets.append(y)
    
    p = torch.cat(preds).numpy()
    t = torch.cat(targets).numpy()
    
    acc = accuracy_score(t, p)
    prec = precision_score(t, p, average='macro', zero_division=0)
    rec  = recall_score(t, p, average='macro', zero_division=0)
    f1   = f1_score(t, p, average='macro', zero_division=0)
    
    print(f"Test Results -> Acc: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}")