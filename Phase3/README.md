# Phase 3: Hierarchical Federated Learning for ECG Classification
Phase 3 implements **Hierarchical Federated Learning (HFL)** with a three-tier architecture:

```
Cloud Server (Global Aggregation)
    ↓
Edge Servers (Cluster Aggregation) × K
    ↓
Clients (Local Training) × N
```

**Patient Clustering**: Groups patients into K clusters (preprocessing step)
- **Note**: Clustering is performed externally using HuBERT-based methods
**Three-tier Architecture**: Cloud Server → Edge Servers → Clients
**Configurable Training**: κ₁ (local rounds) and κ₂ (edge aggregations) parameters

## Key Parameters

### κ₁ (Kappa1) - Local Training Rounds
- **Definition**: Number of local training rounds before Edge aggregation
- **Example**: If κ₁=5, clients train for 5 rounds, then Edge Servers aggregate

### κ₂ (Kappa2) - Edge Aggregations
- **Definition**: Number of Edge aggregations before Cloud aggregation
- **Example**: If κ₂=2, after 2 Edge aggregations, Cloud Server performs global aggregation

### Total Communication Pattern
- **Local rounds**: κ₁
- **Edge aggregations**: Every κ₁ rounds
- **Cloud aggregations**: Every κ₁ × κ₂ rounds

Example with κ₁=5, κ₂=2:
```
Rounds 1-5:   Local training → Edge aggregation
Rounds 6-10:  Local training → Edge aggregation → Cloud aggregation
Rounds 11-15: Local training → Edge aggregation
Rounds 16-20: Local training → Edge aggregation → Cloud aggregation
```
