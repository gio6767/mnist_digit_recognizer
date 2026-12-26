from torch import nn

def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.BatchNorm2d(outputs),   # keeps numbers in a stable range
        nn.ReLU(),
    )

def create_model():
    return nn.Sequential(
        block(1, 32), block(32, 32), nn.MaxPool2d(2),
        block(32, 64), block(64, 64), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 128),
        nn.ReLU(),
        nn.Dropout(0.4),           # randomly off in training, reduces overfitting
        nn.Linear(128, 10),
    )