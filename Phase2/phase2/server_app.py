"""PHASE2: A Flower / PyTorch app with new Flower 1.22 API"""

import torch
import time
import psutil
from datetime import datetime
from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
import logging
import numpy as np

logger = logging.getLogger(__name__)

# Create ServerApp
app = ServerApp()


def get_model_class(model_type: str):
    """Dynamically import model class based on model type"""
    if model_type == "ResNet1D":
        from phase2.task_ResNet1D import Net
    elif model_type == "CNN_LSTM":
        from phase2.task_CNNLSTM import Net
    elif model_type == "CNN1D":
        from phase2.task_CNN1D import Net
    elif model_type == "SE-ResNet1D":
        from phase2.task_SE_ResNet import Net
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    return Net


def get_server_data_loaders(model_type: str):
    """Dynamically import server data loading function based on model type"""
    if model_type == "ResNet1D":
        from phase2.task_ResNet1D import load_centralized_valset, load_centralized_testset
    elif model_type == "CNN_LSTM":
        from phase2.task_CNNLSTM import load_centralized_valset, load_centralized_testset
    elif model_type == "CNN1D":
        from phase2.task_CNN1D import load_centralized_valset, load_centralized_testset
    elif model_type == "SE-ResNet1D":
        from phase2.task_SE_ResNet import load_centralized_valset, load_centralized_testset
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    return load_centralized_valset, load_centralized_testset


def get_test_function(model_type: str):
    """Dynamically import test function based on model type"""
    if model_type == "ResNet1D":
        from phase2.task_ResNet1D import test
    elif model_type == "CNN_LSTM":
        from phase2.task_CNNLSTM import test
    elif model_type == "CNN1D":
        from phase2.task_CNN1D import test
    elif model_type == "SE-ResNet1D":
        from phase2.task_SE_ResNet import test
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    return test


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp using new Flower 1.22 API"""

    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Read run config
    model_type = context.run_config.get("model-type", "CNN_LSTM")
    fraction_train = context.run_config.get("fraction-train", 0.5)
    num_rounds = context.run_config["num-server-rounds"]
    lr = context.run_config.get("lr", 1e-3)
    local_epochs = context.run_config.get("local-epochs", 1)

    # Print experiment header
    print("\n" + "="*80)
    print(" "*25 + "FEDERATED LEARNING EXPERIMENT")
    print("="*80)
    print(f"\n{'Experiment Configuration':-^80}")
    print(f"  Start Time            : {start_datetime}")
    print(f"  Model Type            : {model_type}")
    print(f"  Total Rounds          : {num_rounds}")
    print(f"  Learning Rate         : {lr}")
    print(f"  Local Epochs          : {local_epochs}")
    print(f"  Client Fraction       : {fraction_train}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"  Device                : {device}")
    print("="*80 + "\n")

    # Load global model
    Net = get_model_class(model_type)
    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())

    # Calculate and print model size
    model_size_mb = sum(p.numel() * p.element_size() for p in global_model.parameters()) / (1024**2)
    total_params = sum(p.numel() for p in global_model.parameters())
    print(f"{'Model Information':-^80}")
    print(f"  Model Size            : {model_size_mb:.2f} MB")
    print(f"  Total Parameters      : {total_params:,}")
    print("="*80 + "\n")

    # Load server-side validation and test data
    print(f"[Server] Loading validation and test data...")
    load_val_fn, load_test_fn = get_server_data_loaders(model_type)
    test_fn = get_test_function(model_type)
    valloader = load_val_fn()
    testloader = load_test_fn()

    # Track metrics across rounds
    round_metrics = []
    best_val_acc = 0.0
    best_round = 0

    # Initialize FedAvg strategy
    # Disable client-side evaluation completely by setting min_evaluate_nodes=0
    # (we do server-side evaluation instead)
    strategy = FedAvg(
        fraction_train=fraction_train,
        fraction_evaluate=0.0,  # Don't evaluate on clients
        min_evaluate_nodes=0,  # Minimum 0 nodes for evaluation
        min_available_nodes=2,  # At least 2 nodes must be available
    )

    # Run federated learning for multiple rounds with server-side evaluation
    current_arrays = arrays
    total_comm_size = 0  # Track total communication

    for round_num in range(1, num_rounds + 1):
        round_start_time = time.time()
        elapsed = time.time() - start_time

        print(f"\n{'='*80}")
        print(f"  Round {round_num}/{num_rounds}")
        print(f"  Elapsed Time: {elapsed/60:.1f}min")
        print("="*80)

        # Communication: model download (server -> clients)
        comm_down = model_size_mb

        # Run one round of federated training
        result = strategy.start(
            grid=grid,
            initial_arrays=current_arrays,
            train_config=ConfigRecord({"lr": lr}),
            num_rounds=1,  # Run one round at a time
        )

        # Communication: model upload (clients -> server)
        comm_up = model_size_mb  # Assuming same size
        round_comm = comm_down + comm_up
        total_comm_size += round_comm

        round_time = time.time() - round_start_time

        # Update current model parameters
        current_arrays = result.arrays

        # Print communication info
        print(f"\n{'Communication Info':-^80}")
        print(f"  Model Size            : {model_size_mb:.2f} MB")
        print(f"  Round Transfer        : {round_comm:.2f} MB (↓{comm_down:.2f} + ↑{comm_up:.2f})")
        print(f"  Total Transfer        : {total_comm_size:.2f} MB")
        print(f"  Round Time            : {round_time:.1f}s")

        # Print resource usage
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
        print(f"\n{'System Resources':-^80}")
        print(f"  CPU Usage             : {cpu_percent:.1f}%")
        print(f"  Memory Usage          : {memory.used/(1024**3):.2f}GB / {memory.total/(1024**3):.2f}GB ({memory.percent:.1f}%)")
        if torch.cuda.is_available():
            try:
                import pynvml
                pynvml.nvmlInit()
                for i in range(torch.cuda.device_count()):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    mem_alloc = torch.cuda.memory_allocated(i) / (1024**3)
                    mem_reserved = torch.cuda.memory_reserved(i) / (1024**3)
                    print(f"  GPU {i} Usage          : {util.gpu}%")
                    print(f"  GPU {i} Memory         : {mem_alloc:.2f}GB allocated / {mem_reserved:.2f}GB reserved ({mem_info.used/(1024**3):.2f}GB / {mem_info.total/(1024**3):.2f}GB)")
                pynvml.nvmlShutdown()
            except ImportError:
                # Fallback if pynvml is not available
                for i in range(torch.cuda.device_count()):
                    mem_alloc = torch.cuda.memory_allocated(i) / (1024**3)
                    mem_reserved = torch.cuda.memory_reserved(i) / (1024**3)
                    print(f"  GPU {i} Memory         : {mem_alloc:.2f}GB allocated / {mem_reserved:.2f}GB reserved")

        # Server-side evaluation on validation set
        print(f"\n{'Validation Results':-^80}")
        eval_model = Net()
        eval_model.load_state_dict(result.arrays.to_torch_state_dict())
        eval_model.to(device)

        # Note: Phase 2 test function returns a dict
        metrics = test_fn(eval_model, valloader, device)
        val_loss = metrics["loss"]
        val_acc = metrics["accuracy"]
        val_precision = metrics["precision"]
        val_recall = metrics["recall"]
        val_f1 = metrics["f1"]

        # Calculate confusion matrix elements for display
        eval_model.eval()
        tp = tn = fp = fn = 0
        with torch.no_grad():
            for x, y in valloader:
                x, y = x.to(device), y.to(device)
                outputs = eval_model(x)
                preds = outputs.argmax(1)
                # Simple logic for confusion matrix display in 5-class context 
                # (This is just an approximation/example since we have 5 classes)
                # You might want to skip detailed confusion matrix printing for 5-class 
                # unless you want a 5x5 matrix
                pass

        print(f"  Loss                  : {val_loss:.4f}")
        print(f"  Accuracy              : {val_acc:.4f} ({val_acc*100:.2f}%)")
        print(f"  Precision             : {val_precision:.4f}")
        print(f"  Recall                : {val_recall:.4f}")
        print(f"  F1 Score              : {val_f1:.4f}")

        # Track best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_round = round_num
            print(f"\n  ★ New best model! (Accuracy: {best_val_acc:.4f})")

        # Store metrics
        round_metrics.append({
            'round': round_num,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_f1': val_f1
        })

    # Final evaluation on test set
    print(f"\n{'='*80}")
    print(f"{'FINAL TEST RESULTS':-^80}")
    print("="*80)

    final_model = Net()
    final_model.load_state_dict(result.arrays.to_torch_state_dict())
    final_model.to(device)

    test_metrics = test_fn(final_model, testloader, device)
    test_loss = test_metrics["loss"]
    test_acc = test_metrics["accuracy"]
    test_precision = test_metrics["precision"]
    test_recall = test_metrics["recall"]
    test_f1 = test_metrics["f1"]

    print(f"  Loss                  : {test_loss:.4f}")
    print(f"  Accuracy              : {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"  Precision             : {test_precision:.4f}")
    print(f"  Recall                : {test_recall:.4f}")
    print(f"  F1 Score              : {test_f1:.4f}")

    # Performance trend analysis
    total_time = time.time() - start_time
    print(f"\n{'='*80}")
    print(f"{'EXPERIMENT SUMMARY':-^80}")
    print("="*80)

    print(f"\n{'Time Statistics':-^80}")
    print(f"  Total Training Time   : {total_time/60:.1f} min ({total_time:.1f}s)")
    print(f"  Average Round Time    : {total_time/num_rounds:.1f}s")

    print(f"\n{'Communication Statistics':-^80}")
    print(f"  Total Data Transfer   : {total_comm_size:.2f} MB")
    print(f"  Average per Round     : {total_comm_size/num_rounds:.2f} MB")
    print(f"  Model Size            : {model_size_mb:.2f} MB")

    print(f"\n{'Best Model Information':-^80}")
    print(f"  Best Validation Acc   : {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    print(f"  Best Round            : {best_round}")
    print(f"  Final Test Acc        : {test_acc:.4f} ({test_acc*100:.2f}%)")

    # Performance trend
    if len(round_metrics) >= 2:
        first_acc = round_metrics[0]['val_acc']
        last_acc = round_metrics[-1]['val_acc']
        improvement = last_acc - first_acc

        print(f"\n{'Performance Trend':-^80}")
        print(f"  Initial Val Acc       : {first_acc:.4f}")
        print(f"  Final Val Acc         : {last_acc:.4f}")
        print(f"  Improvement           : {improvement:+.4f} ({improvement*100:+.2f}%)")

        # Check convergence (last 3 rounds)
        if len(round_metrics) >= 3:
            last_3_acc = [m['val_acc'] for m in round_metrics[-3:]]
            acc_std = torch.tensor(last_3_acc).std().item()
            print(f"  Last 3 Rounds Std Dev : {acc_std:.4f}")
            if acc_std < 0.01:
                print(f"  Convergence           : ✓ Converged (std < 0.01)")
            else:
                print(f"  Convergence           : ✗ Not converged")

        # Check overfitting
        train_loss = round_metrics[-1].get('train_loss', None)
        val_loss = round_metrics[-1]['val_loss']
        if train_loss is not None:
            if val_loss > train_loss * 1.2:
                print(f"  Overfitting Warning   : Val loss > 1.2× train loss")

    print(f"\n{'='*80}")
    print(f"  Experiment completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")

    # Save final model to disk
    print(f"[Server] Saving final {model_type} model to disk...")
    torch.save(result.arrays.to_torch_state_dict(), f"final_model_{model_type}.pt")
    logger.info(f"[Server] Model saved as final_model_{model_type}.pt")