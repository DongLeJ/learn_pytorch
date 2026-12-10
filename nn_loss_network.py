from torch import nn
from torch.utils.data import DataLoader
import torchvision

dataset = torchvision.datasets.CIFAR10(
    "./dataset/cifar10_data",
    train=False,
    transform=torchvision.transforms.ToTensor(),
    download=True,
)
dataloader = DataLoader(dataset, batch_size=1)


class Demo(nn.Module):
    def __init__(self):
        super().__init__()
        self.model1 = nn.Sequential(
            nn.Conv2d(3, 32, 5, padding=2),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 5, padding=2),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 5, padding=2),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(1024, 64),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        x = self.model1(x)
        return x


demo = Demo()
loss_cross = nn.CrossEntropyLoss()
for data in dataloader:
    imgs, targets = data
    outputs = demo(imgs)
    result_loss = loss_cross(outputs, targets)
    # print(outputs)
    # print(targets)
    # result_loss.backward()
    print(result_loss)
