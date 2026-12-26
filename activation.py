import torch

values = torch.tensor([-3.0, -0.5, 0.0, 0.7, 5.0])

print("Before:", values)
print("After: ", torch.relu(values))