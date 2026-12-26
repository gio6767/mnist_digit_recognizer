import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

train_data = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transforms.ToTensor(),
)

image, label = train_data[7]

torch.set_printoptions(linewidth=200, precision=1)  # keep each row on one line

print("Image shape:", image.shape)
print("Label:", label)
print(image[0])                       # the 28 x 28 grid of pixels
print("Smallest:", image.min().item())
print("Largest:", image.max().item())

plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Label: {label}")
plt.show()