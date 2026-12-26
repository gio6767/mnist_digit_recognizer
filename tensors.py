import torch

a = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])

print("Shape:", a.shape)
print("One item:", a[1, 0])        # [row, column]
print("Doubled:", a * 2)

flat = a.flatten()
print("Flat:", flat)
print("Flat shape:", flat.shape)