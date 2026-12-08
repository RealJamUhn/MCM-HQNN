import random
from image_gen import image_tensors, label_tensors
from hybrid_model import HybridNN
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

def train_model(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    indices = list(range(320))
    random.shuffle(indices)

    model=HybridNN()
    optimizer=optim.Adam(model.parameters(), lr=0.01)
    criterion=nn.CrossEntropyLoss()

    for i in range(15):
        for j in range(7):
            optimizer.zero_grad()
            batch_indices = indices[(i*7+j)*3 : (i*7+j)*3+3]
            outputs = model(torch.stack([image_tensors[idx] for idx in batch_indices]))
            loss = criterion(outputs, torch.stack([label_tensors[idx] for idx in batch_indices]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        print(f"{loss.item():.4f}")
        
    torch.save(model.state_dict(), "final_model.pt")
