import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import create_model

EPOCHS = 15

torch.manual_seed(42)
to_tensor = transforms.ToTensor()
augment = transforms.Compose([
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ToTensor(),
])

train_data = datasets.MNIST("data", train=True, download=True, transform=augment)
test_data = datasets.MNIST("data", train=False, download=True, transform=to_tensor)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64)

model = create_model()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=0.003, epochs=EPOCHS, steps_per_epoch=len(train_loader))

for epoch in range(EPOCHS):
    model.train()                              # training mode
    for images, labels in train_loader:
        loss = loss_fn(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()                       # adjust the step size

    model.eval()                               # testing mode
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            correct += (model(images).argmax(dim=1) == labels).sum().item()
    print(f"Epoch {epoch + 1}/{EPOCHS}: test accuracy {correct / len(test_data):.2%}")

torch.save(model.state_dict(), "digit_model.pth")
print("Model saved!")