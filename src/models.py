import torch
import torch.nn as nn


class FiveLayerCNN(nn.Module):
    def __init__(self, k: int = 64, num_classes: int = 10):
        super().__init__()
        self.k = k

        self.conv1 = nn.Conv2d(3, k, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(k)
        self.pool1 = nn.MaxPool2d(kernel_size=1)

        self.conv2 = nn.Conv2d(k, 2 * k, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(2 * k)
        self.pool2 = nn.MaxPool2d(kernel_size=2)

        self.conv3 = nn.Conv2d(2 * k, 4 * k, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(4 * k)
        self.pool3 = nn.MaxPool2d(kernel_size=2)

        self.conv4 = nn.Conv2d(4 * k, 8 * k, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(8 * k)
        self.pool4 = nn.MaxPool2d(kernel_size=8)

        self.relu = nn.ReLU()
        self.fc = nn.Linear(8 * k, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu(self.bn3(self.conv3(x))))
        x = self.pool4(self.relu(self.bn4(self.conv4(x))))
        return self.fc(x.flatten(1))


if __name__ == "__main__":
    model = FiveLayerCNN(k=64)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    out = model(torch.randn(2, 3, 32, 32))
    print(f"Output shape: {tuple(out.shape)} | Params (k=64): {n_params:,}")