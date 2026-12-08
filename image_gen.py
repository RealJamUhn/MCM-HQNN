from sklearn.datasets import load_digits
import torch
import numpy as np

digits=load_digits()
mask = (digits.target == 0) | (digits.target == 1)
rng = np.random.RandomState(43)
indices = rng.permutation(mask.sum())
dset=(digits.images[mask].reshape(-1, 64)/16.0)[indices]
labels=digits.target[mask][indices]
image_tensors=[]
label_tensors=[]

for i in range(320):
    image_tensors.append(torch.tensor(dset[i]).float())
    label_tensors.append(torch.tensor(labels[i]).long())

test_set=torch.tensor(dset[320:].tolist()).float()
test_labels=torch.tensor(labels[320:].tolist()).long()
