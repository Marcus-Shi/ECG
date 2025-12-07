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
LR = 0.0005
EPOCHS = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = r"/home/ik2200-2025-g3/PRE_TEST/PRE/data/npy"

# Signal processing: baseline removal + lowpass + normalization
def preprocess(x):
    if x.shape[0] != 12: x = x.T

    # remove baseline using double median filter
    for i in range(12):
        base = medfilt(medfilt(x[i], 21), 61)
        x[i] -= base

    # 35Hz lowpass filter
    taps = firwin(101, 35, fs=FS, window='hamming')
    x = convolve(x, taps[None, :], mode='same')

    # z-score normalization
    mu = np.mean(x, axis=1, keepdims=True)
    std = np.std(x, axis=1, keepdims=True) + 1e-6
    return (x - mu) / std

# Cut the signal into 8 segments based on R-peaks
def get_segments(x):
    target_n = 8
    seg_len = 80
    half = 40
    
    # smooth signal to help finding peaks
    ref = savgol_filter(x[0], 11, 2)
    
    peaks = []
    for thres in [0.3, 0.15, 0.05]:
        peaks, _ = find_peaks(ref, prominence=thres, distance=30, width=5)
        if len(peaks) >= target_n: break
            
    # if not enough peaks, use uniform grid
    if len(peaks) < target_n:
        grid = np.linspace(half, x.shape[1] - half - 1, target_n, dtype=int)
        peaks = np.concatenate([peaks, grid])
        
    centers = np.sort(np.unique(peaks).astype(int))[:target_n]
    
    # padding if needed
    if len(centers) < target_n:
        centers = np.pad(centers, (0, target_n - len(centers)), 'edge')

    out = np.zeros((12, target_n * seg_len), dtype=np.float32)
    ptr = 0
    for c in centers:
        s, e = c - half, c + half
        
        # check boundaries
        s_idx, e_idx = max(0, s), min(x.shape[1], e)
        seg = x[:, s_idx:e_idx]
        
        # zero padding
        pl, pr = max(0, -s), max(0, e - x.shape[1])
        if pl > 0 or pr > 0:
            seg = np.pad(seg, ((0,0), (pl, pr)))
            
        out[:, ptr:ptr+seg_len] = seg
        ptr += seg_len
        
    return out

# Custom dataset to load npy files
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

# CNN model with 3 layers
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(12, 54, 15, padding=7), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.2),
            
            nn.Conv1d(54, 26, 11, padding=5), nn.ReLU(),
            nn.MaxPool1d(3), nn.Dropout(0.2),
            
            nn.Conv1d(26, 35, 13, padding=6), nn.ReLU(),
            nn.MaxPool1d(3), nn.Dropout(0.2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(35, 2)
        )

    def forward(self, x):
        return self.head(self.features(x))

if __name__ == "__main__":
    # Load data
    train_ds = ECGDataset(f"{DATA_ROOT}/X_train.npy", f"{DATA_ROOT}/y_train.npy")
    val_ds   = ECGDataset(f"{DATA_ROOT}/X_val.npy",   f"{DATA_ROOT}/y_val.npy")
    test_ds  = ECGDataset(f"{DATA_ROOT}/X_test.npy",  f"{DATA_ROOT}/y_test.npy")

    train_loader = DataLoader(train_ds, batch_size=BS, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_ds, batch_size=BS, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_ds, batch_size=BS, shuffle=False, num_workers=4)

    # Init model and optimizer
    model = Net().to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_loss = 1e9
    patience = 3
    no_improve = 0
    
    print("Start training...")

    for epoch in range(EPOCHS):
        # train
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
        
        train_loss /= len(train_ds)

        # validation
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

        # early stopping check
        if val_loss < best_loss:
            best_loss = val_loss
            no_improve = 0
            torch.save(model.state_dict(), "best.pth")
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stopping!")
                break

    print("\nTesting...")
    model.load_state_dict(torch.load("best.pth"))
    model.eval()
    
    preds, targets = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(DEVICE)
            preds.append(model(x).argmax(1).cpu())
            targets.append(y)
            
    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()
    
    # calc metrics
    tp = ((preds == 1) & (targets == 1)).sum()
    fp = ((preds == 1) & (targets == 0)).sum()
    fn = ((preds == 0) & (targets == 1)).sum()
    
    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall    = tp / (tp + fn + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)
    
    print(f"Results -> Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")