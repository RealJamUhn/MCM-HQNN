from hybrid_model import HybridNN
import torch
from image_gen import test_set, test_labels
from train import train_model
import os

seeds=[10, 20, 30, 40, 50]
for seed in seeds:

    train_model(seed=seed)

    model=HybridNN()
    model.load_state_dict(torch.load("final_model.pt"))
    model.eval()

    with torch.no_grad():
        outputs=model(test_set)
        _, predicted = torch.max(outputs, 1)
        correct = (predicted == test_labels).sum().item()
        accuracy = correct / test_labels.size(0)
        print(f"Test Accuracy: {accuracy:.4f}")
    os.remove("final_model.pt")
