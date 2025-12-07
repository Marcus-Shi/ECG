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
LR = 0.0005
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

# SE-ResNet Model
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1)
        return x * w

class SEResBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.conv2 = nn.Conv1d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        
        self.se = SEBlock(out_c, reduction=16)

        self.shortcut = nn.Identity()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm1d(out_c)
            )

    def forward(self, x):
        out = self.dropout(self.relu(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += self.shortcut(x)
        return self.relu(out)

class SEResNet1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.init_conv = nn.Sequential(
            nn.Conv1d(12, 64, 7, 2, 3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(3, 2, 1)
        )
        self.layer1 = SEResBlock(64, 64, stride=1)
        self.layer2 = SEResBlock(64, 128, stride=2)
        self.layer3 = SEResBlock(128, 256, stride=2)
        self.layer4 = SEResBlock(256, 512, stride=2)
        
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512, 5)

    def forward(self, x):
        x = self.init_conv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)

if __name__ == "__main__":
    train_loader = DataLoader(ECGDataset(f"{DATA_ROOT}/X_train.npy", f"{DATA_ROOT}/y_train.npy"), batch_size=BS, shuffle=True, num_workers=4)
    val_loader   = DataLoader(ECGDataset(f"{DATA_ROOT}/X_val.npy",   f"{DATA_ROOT}/y_val.npy"),   batch_size=BS, shuffle=False, num_workers=4)
    test_loader  = DataLoader(ECGDataset(f"{DATA_ROOT}/X_test.npy",  f"{DATA_ROOT}/y_test.npy"),  batch_size=BS, shuffle=False, num_workers=4)

    model = SEResNet1D().to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_loss = 1e9
    patience = 3
    no_improve = 0
    
    print("Start training SE-ResNet (5-class)...")

    for epoch in range(EPOCHS):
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
            torch.save(model.state_dict(), "best_seresnet_5class.pth")
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stopping!")
                break

    print("\nTesting...")
    model.load_state_dict(torch.load("best_seresnet_5class.pth"))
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