from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
from phase3.task import Net, load_centralized_valset, load_centralized_testset, test
import torch
import time

app = ServerApp()

@app.main()
def main(grid: Grid, context: Context) -> None:
    
    
    num_rounds = context.run_config["num-server-rounds"]
    lr = context.run_config["learning-rate"]
    
    print(f"--- Starting HFL Server for {num_rounds} Rounds ---")

    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())
    
    # Define Cloud strategy
    strategy = FedAvg(
        fraction_train=1.0,       
        fraction_evaluate=0,      
        min_train_nodes=2,        
        min_evaluate_nodes=0,     
        min_available_nodes=2,    
    )

    # Start Cloud Server (use validation set during training)
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=global_evaluate_val,
    )

    print("\n--- Federated Learning Finished ---")

    # Final evaluation on test set (only once after all rounds)
    print("\n" + "="*80)
    print("FINAL EVALUATION ON TEST SET")
    print("="*80)
    final_model = Net()
    final_model.load_state_dict(result.arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    testloader = load_centralized_testset()
    test_metrics = test(final_model, testloader, device)

    print(f"\nFinal Test Results:")
    print(f"   >>> Accuracy : {test_metrics['accuracy']:.4f}")
    print(f"   >>> F1 Score : {test_metrics['f1']:.4f}")
    print(f"   >>> Precision: {test_metrics['precision']:.4f}")
    print(f"   >>> Recall   : {test_metrics['recall']:.4f}")
    print(f"   >>> Loss     : {test_metrics['loss']:.4f}")
    print("="*80 + "\n")

    torch.save(result.arrays.to_torch_state_dict(), "final_model_hierarchical.pt")

def global_evaluate_val(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    # Use validation set during training
    print(f"\n[Global Server] Round {server_round} Validation Started...")
    start_time = time.time()

    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    valloader = load_centralized_valset()

    metrics = test(model, valloader, device)

    eval_time = time.time() - start_time

    print(f"[Global Server] Round {server_round} Validation Result:")
    print(f"   >>> Accuracy : {metrics['accuracy']:.4f}")
    print(f"   >>> F1 Score : {metrics['f1']:.4f}")
    print(f"   >>> Precision: {metrics['precision']:.4f}")
    print(f"   >>> Recall   : {metrics['recall']:.4f}")
    print(f"   >>> Loss     : {metrics['loss']:.4f}")
    print(f"   >>> Time     : {eval_time:.2f}s")

    return MetricRecord(metrics)
