# ECG Classification with Federated Learning

## Brief Overview
This repository contains a three-phase project developing Deep Learning models for ECG classification, progressing from centralized training baselines to advanced Hierarchical Federated Learning (HFL) architectures.

## Repository Structure
The project is organized into three distinct phases:
- Phase 1 (Centralized): Standalone PyTorch scripts for training baseline models (CNN, ResNet, SE-ResNet, CNN-LSTM) on 2-class and 5-class ECG datasets.

- Phase 2 (Federated Learning): A standard Federated Learning (FL) implementation using the Flower framework.

- Phase 3 (Hierarchical FL): An advanced Hierarchical Federated Learning (HFL) system with a Cloud-Edge-Client architecture.

## Installation & Requirements
Ensure you have Python installed (>=3.9) Otherwise, you may not update your flower framework by pip instantly. Also, The project primarily relies on torch, flwr, numpy, and scikit-learn.
```
# General requirements
pip install torch torchvision numpy scipy scikit-learn

# For Federated Learning (Phase 2 & 3)
pip install "flwr[simulation]>=1.10.0" flwr-datasets[vision]
```
## How to run
You can read detailed information by detailed README.md in directory Phase2.