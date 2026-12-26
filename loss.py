import torch
from torch import nn

loss_fn = nn.CrossEntropyLoss()
correct = torch.tensor([3])        # the real answer is 3

#                        0    1    2    3    4    5    6    7    8    9
good   = torch.tensor([[0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
unsure = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
wrong  = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0]])

print("Good:  ", loss_fn(good, correct).item())
print("Unsure:", loss_fn(unsure, correct).item())
print("Wrong: ", loss_fn(wrong, correct).item())