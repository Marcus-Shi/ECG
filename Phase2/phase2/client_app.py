"""PHASE2: A Flower / PyTorch app with new Flower 1.22 API"""

import torch
import time
import psutil
from flwr.app import ArrayRecord, Message, MetricRecord, RecordDict, Context
from flwr.clientapp import ClientApp
import logging

logger = logging.getLogger(__name__)

# Flower ClientApp
app = ClientApp()


def get_model_and_task(model_type: str):
    """Dynamically import model and task functions based on model type"""
    if model_type == "ResNet1D":
        from phase2.task_ResNet1D import Net, load_data, train_one_epoch, test
    elif model_type == "CNN_LSTM":
        from phase2.task_CNNLSTM import Net, load_data, train_one_epoch, test
    elif model_type == "CNN1D":
        from phase2.task_CNN1D import Net, load_data, train_one_epoch, test
    elif model_type == "SE-ResNet1D":
        from phase2.task_SE_ResNet import Net, load_data, train_one_epoch, test
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    return Net, load_data, train_one_epoch, test


@app.train()
def train_fn(msg: Message, context: Context):
    """Train the model on local data using new Flower API

    NOTE: Client only trains on local data and returns model parameters.
    Validation is performed on the server side only.
    """

    # Get model type from config
    model_type = context.run_config.get("model-type", "CNN_LSTM")
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    local_epochs = context.run_config["local-epochs"]
    lr = context.run_config.get("lr", 1e-3)
    batch_size = context.run_config.get("batch-size", 32)

    # Print client training header
    print(f"\n{'='*60}")
    print(f"  Client {partition_id} - Training Round")
    print(f"{'='*60}")
    print(f"  Model Type            : {model_type}")
    print(f"  Local Epochs          : {local_epochs}")
    print(f"  Learning Rate         : {lr}")

    # Load model class and functions
    Net, load_data, train_one_epoch, _ = get_model_and_task(model_type)

    # Initialize model and load weights from server
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load training data only (no validation data on client)
    # Note: Phase 2 load_data returns (patient_dataloaders, val_loader)
    # We iterate over patient dataloaders for training
    patient_dataloaders, _ = load_data(partition_id, num_partitions, batch_size)
    
    # Combine patient dataloaders or iterate through them
    # For reporting, calculate total samples
    num_samples = sum(len(loader.dataset) for loader in patient_dataloaders.values())

    print(f"  Training Samples      : {num_samples}")
    print(f"  Patient Clusters      : {len(patient_dataloaders)}")

    # Resource monitoring before training
    cpu_before = psutil.cpu_percent(interval=0.1)
    mem_before = psutil.virtual_memory()

    print(f"\n{'Resource Usage (Before Training)':-^60}")
    print(f"  CPU Usage             : {cpu_before:.1f}%")
    print(f"  Memory Usage          : {mem_before.used/(1024**3):.2f}GB / {mem_before.total/(1024**3):.2f}GB ({mem_before.percent:.1f}%)")

    # Train
    print(f"\n{'Training Progress':-^60}")
    start_time = time.time()
    
    # Train across all patient clusters for local_epochs
    epoch_losses = []
    for epoch in range(local_epochs):
        for pid, loader in patient_dataloaders.items():
            loss = train_one_epoch(model, loader, device, lr)
            epoch_losses.append(loss)
            
    train_loss = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0
    train_time = time.time() - start_time

    # Resource monitoring after training
    cpu_after = psutil.cpu_percent(interval=0.1)
    mem_after = psutil.virtual_memory()

    # Calculate throughput
    total_samples_processed = num_samples * local_epochs
    throughput = total_samples_processed / train_time if train_time > 0 else 0

    # Print training results
    print(f"\n{'Training Results':-^60}")
    print(f"  Training Loss         : {train_loss:.4f}")
    print(f"  Training Time         : {train_time:.2f}s")
    print(f"  Throughput            : {throughput:.1f} samples/sec")

    print(f"\n{'Resource Usage (After Training)':-^60}")
    print(f"  CPU Usage             : {cpu_before:.1f}% → {cpu_after:.1f}% ({cpu_after-cpu_before:+.1f}%)")
    print(f"  Memory Usage          : {mem_before.percent:.1f}% → {mem_after.percent:.1f}% ({mem_after.percent-mem_before.percent:+.1f}%)")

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

    print(f"{'='*60}\n")

    logger.info(f"[Client {partition_id}] Training complete. Loss: {train_loss:.4f}, Time: {train_time:.2f}s")

    # Construct and return reply Message (only model parameters, no data)
    model_record = ArrayRecord(model.state_dict())
    metrics = {
        "train_loss": train_loss,
        "num-examples": num_samples,
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"arrays": model_record, "metrics": metric_record})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate_fn(msg: Message, context: Context):
    """Client-side evaluation
    """
    logger.info(f"[Client] Evaluate function called (currently not used)")

    # Return metrics with num-examples (required by server for aggregation)
    # Even though evaluation happens on server, we need to provide this key
    metric_record = MetricRecord({"num-examples": 0})
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)