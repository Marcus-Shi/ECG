"""CNN-LSTM Task Module for 5-Class ECG Classification

Contains CNN-LSTM model definition, data loading, training and testing functions
for 5-class arrhythmia classification.
"""

import torch
import torch.nn as nn
import numpy as np
import os
from collections import OrderedDict
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

# ==================== Configuration ====================
DATA_ROOT = "./data"

# ==================== Model Definition ====================

class Net(nn.Module):
    """CNN-LSTM architecture for ECG 5-class classification"""
    
    def __init__(self, in_channels=12, seq_len=1000, num_classes=5, p_drop=0.2,
                 lstm_hidden=100, lstm_layers=3):
        super().__init__()
        
        # CNN feature extraction
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, out_channels=54, kernel_size=15, stride=1, padding=7),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),    # L: 640 -> 320
            nn.Dropout(p_drop)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(54, 54, kernel_size=11, stride=1, padding=5),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3),    # L: 320 -> 106
            nn.Dropout(p_drop)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(54, 54, kernel_size=13, stride=1, padding=6),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3),    # L: 106 -> 35
            nn.Dropout(p_drop)
        )

        # LSTM temporal modeling
        self.lstm = nn.LSTM(
            input_size=54,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=p_drop if lstm_layers > 1 else 0
        )

        # Classifier
        self.fc = nn.Linear(lstm_hidden, num_classes)

    def forward(self, x):
        # Accept (B,12,L) or (B,L,12)
        if x.dim() != 3:
            if x.dim() == 2:
                x = x.unsqueeze(1)
            else:
                raise ValueError(f"Expect 3D, got {x.shape}")
        
        # Ensure shape is (B, C, L)
        if x.shape[1] != 12 and x.shape[2] == 12:
            x = x.permute(0, 2, 1).contiguous()

        # CNN feature extraction
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        # Prepare for LSTM: (B, T, F)
        x = x.permute(0, 2, 1).contiguous()

        # LSTM: use last hidden state
        out, (h_n, c_n) = self.lstm(x)
        last = h_n[-1]
        logits = self.fc(last)
        return logits

# ==================== Data Loading ====================

def load_data(partition_id: int, num_partitions: int, batch_size: int):
    """Load preprocessed ECG data for 5-class classification

    Args:
        partition_id: ID of this partition/client
        num_partitions: Total number of partitions
        batch_size: Batch size for DataLoaders

    Returns:
        patient_dataloaders: Dict of DataLoaders grouped by patient ID
        val_loader: Validation DataLoader
    """
    print(f"[CNN_LSTM-5Class] Loading data for partition {partition_id}...")

    # 1. Load data
    X_train = np.load(os.path.join(DATA_ROOT, "X_train.npy"))
    y_train = np.load(os.path.join(DATA_ROOT, "y_train_preprocessed.npy"))
    
    # 2. Filter by Partition ID (Cluster)
    cluster_mask = (y_train[:, 8] == partition_id)
    X_cluster = X_train[cluster_mask]
    y_cluster = y_train[cluster_mask]
    
    if len(X_cluster) == 0:
        print(f"[CNN_LSTM-5Class] Warning: Cluster {partition_id} has no data.")
        return {}, None
        
    print(f"[CNN_LSTM-5Class] Client {partition_id}: {len(X_cluster)} samples found.")

    # 3. Grouped by Pseudo Patient ID (Column 5)
    patient_ids = np.unique(y_cluster[:, 5])
    patient_dataloaders = {}
    
    for pid in patient_ids:
        p_mask = (y_cluster[:, 5] == pid)
        X_p = X_cluster[p_mask]
        y_p = y_cluster[p_mask]
        
        y_p_labels = np.argmax(y_p[:, 0:5], axis=1)
        
        tensor_x = torch.Tensor(X_p)
        tensor_y = torch.LongTensor(y_p_labels)
        
        dataset = TensorDataset(tensor_x, tensor_y)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        patient_dataloaders[pid] = loader

    # 4. Load the validation set
    X_val = np.load(os.path.join(DATA_ROOT, "X_val.npy"))
    y_val = np.load(os.path.join(DATA_ROOT, "y_val.npy"))
    
    if y_val.shape[1] <= 8:
        val_loader = None
    else:
        val_mask = (y_val[:, 8] == partition_id)
        if np.sum(val_mask) > 0:
            X_val_c = X_val[val_mask]
            y_val_c = y_val[val_mask]
            y_val_labels = np.argmax(y_val_c[:, 0:5], axis=1)
            
            val_dataset = TensorDataset(torch.Tensor(X_val_c), torch.LongTensor(y_val_labels))
            val_loader = DataLoader(val_dataset, batch_size=batch_size)
        else:
            val_loader = None

    return patient_dataloaders, val_loader

def load_centralized_valset():
    """Load centralized validation set"""
    X_val = np.load(os.path.join(DATA_ROOT, "X_val.npy"))
    y_val = np.load(os.path.join(DATA_ROOT, "y_val.npy"))

    y_labels = np.argmax(y_val[:, 0:5], axis=1)
    dataset = TensorDataset(torch.Tensor(X_val), torch.LongTensor(y_labels))
    return DataLoader(dataset, batch_size=128)

def load_centralized_testset():
    """Load centralized test set"""
    X_test = np.load(os.path.join(DATA_ROOT, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_ROOT, "y_test.npy"))

    y_labels = np.argmax(y_test[:, 0:5], axis=1)
    dataset = TensorDataset(torch.Tensor(X_test), torch.LongTensor(y_labels))
    return DataLoader(dataset, batch_size=128)

# ==================== Training and Testing ====================

def train_one_epoch(net, trainloader, device, lr, optimizer=None):
    """Train the model for one epoch"""
    criterion = torch.nn.CrossEntropyLoss().to(device)
    # Only create optimizer if not provided
    if optimizer is None:
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()

    total_loss = 0.0
    if len(trainloader) == 0:
        return 0.0

    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        output = net(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(trainloader)

def test(net, testloader, device, log_confusion: bool = False):
    """Validate the model on the test/validation set"""
    if testloader is None:
        return {
            "loss": 0.0, "accuracy": 0.0, 
            "precision": 0.0, "recall": 0.0, "f1": 0.0
        }
        
    net.to(device)
    net.eval()
    criterion = torch.nn.CrossEntropyLoss()
    
    total_loss = 0.0
    all_labels = []
    all_preds = []
    
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            
    avg_loss = total_loss / len(testloader) if len(testloader) > 0 else 0.0
    
    # Calculate metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )
    acc = accuracy_score(all_labels, all_preds)

    if log_confusion:
        labels_np = np.array(all_labels)
        preds_np = np.array(all_preds)
        num_classes = 5
        conf = np.zeros((num_classes, num_classes), dtype=int)
        for t, p in zip(labels_np, preds_np):
            conf[t, p] += 1
        print("\n[CNN_LSTM-5Class] Diagnostics:")
        print("  Prediction distribution:", np.bincount(preds_np, minlength=num_classes).tolist())
        print("  Label distribution      :", np.bincount(labels_np, minlength=num_classes).tolist())
        print("  Confusion matrix:")
        print(conf.tolist())
    
    return {
        "loss": avg_loss,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }