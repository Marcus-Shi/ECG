import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from scipy.signal import find_peaks, savgol_filter, firwin, convolve, medfilt

# Hyperparameters
FS = 100
BS = 64
LR = 0.001 
EPOCHS = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = r"/home/ik2200-2025-g3/PRE_TEST/PRE/data/npy"

# Signal processing
def preprocess(x):
    if x.shape[0] != 12: x = x.T
    
    # remove baseline
    for i in range(12):
        base = medfilt(medfilt(x[i], 21), 61)
        x[i] -= base

    # lowpass 35hz
    taps = firwin(101, 35, fs=FS, window='hamming')
    x = convolve(x, taps[None, :], mode='same')

    # normalize
    mu = np.mean(x, axis=1, keepdims=True)
    std = np.std(x, axis=1, keepdims=True) + 1e-6
    return (x - mu) / std

# Segment extraction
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
        if pl > 0 or pr > 0:
            seg = np.pad(seg, ((0,0), (pl, pr)))
            
        out[:, ptr:ptr+seg_len] = seg
        ptr += seg_len
    return out

class ECGDataset(Dataset):
    def __init__(self, x_path, y_path):
        self.x = np.load(x_path)
        self.y = torch.tensor(np.load(y_path)).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        data = preprocess(self.x[idx])
        data = get_segments(data)
        return torch.from_numpy(data), self.y[idx]

# CNN + LSTM Model
class CNN_LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        # CNN layers to extract features
        self.cnn = nn.Sequential(
            nn.Conv1d(12, 54, 15, padding=7), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.2), # 640 -> 320
            
            nn.Conv1d(54, 54, 11, padding=5), nn.ReLU(),
            nn.MaxPool1d(3), nn.Dropout(0.2), # 320 -> 106
            
            nn.Conv1d(54, 54, 13, padding=6), nn.ReLU(),
            nn.MaxPool1d(3), nn.Dropout(0.2), # 106 -> 35
        )
        
        # LSTM layer
        # Input to LSTM: (Batch, Seq_Len, Features)
        self.lstm = nn.LSTM(input_size=54, hidden_size=100, num_layers=3, 
                            batch_first=True, dropout=0.2)
        
        self.fc = nn.Linear(100, 2)

    def forward(self, x):
        # x: (B, 12, 640)
        x = self.cnn(x)     # -> (B, 54, 35)
        
        # Prepare for LSTM: permute to (B, 35, 54)
        x = x.permute(0, 2, 1)
        
        # LSTM output
        out, (hn, cn) = self.lstm(x)
        
        # Take the last hidden state
        last_hidden = hn[-1]
        return self.fc(last_hidden)

if __name__ == "__main__":
    train_ds = ECGDataset(f"{DATA_ROOT}/X_train.npy", f"{DATA_ROOT}/y_train.npy")
    val_ds   = ECGDataset(f"{DATA_ROOT}/X_val.npy",   f"{DATA_ROOT}/y_val.npy")
    test_ds  = ECGDataset(f"{DATA_ROOT}/X_test.npy",  f"{DATA_ROOT}/y_test.npy")

    train_loader = DataLoader(train_ds, batch_size=BS, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_ds, batch_size=BS, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_ds, batch_size=BS, shuffle=False, num_workers=4)

    model = CNN_LSTM().to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_loss = 1e9
    patience = 3
    no_improve = 0
    
    print("Start training CNN-LSTM...")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            
            # clip grads for LSTM stability
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            train_loss += loss.item() * len(y)
        
        train_loss /= len(train_ds)

        model.eval()
        val_loss, correct = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                val_loss += loss_fn(out, y).item() * len(y)
                correct += (out.argmax(1) == y).sum().item()
        
        val_loss /= len(val_ds)
        acc = correct / len(val_ds)

        print(f"Ep {epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Acc: {acc:.3f}")

        if val_loss < best_loss:
            best_loss = val_loss
            no_improve = 0
            torch.save(model.state_dict(), "best_cnn_lstm.pth")
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stopping!")
                break

    print("\nTesting...")
    model.load_state_dict(torch.load("best_cnn_lstm.pth"))
    model.eval()
    
    preds, targets = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(DEVICE)
            preds.append(model(x).argmax(1).cpu())
            targets.append(y)
            
    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()
    
    tp = ((preds == 1) & (targets == 1)).sum()
    fp = ((preds == 1) & (targets == 0)).sum()
    fn = ((preds == 0) & (targets == 1)).sum()
    
    eps = 1e-8
    prec = tp / (tp + fp + eps)
    rec  = tp / (tp + fn + eps)
    f1   = 2 * prec * rec / (prec + rec + eps)
    
    print(f"Results -> Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}")