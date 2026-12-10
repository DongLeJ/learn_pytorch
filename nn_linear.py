import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader


class Demo(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(196608, 10)

    def forward(self, input):
        output = self.linear(input)
        return output


demo = Demo()

dataset = torchvision.datasets.CIFAR10(
    "./dataset/cifar10_data",
    train=False,
    transform=torchvision.transforms.ToTensor(),
    download=True,
)

dataloader = DataLoader(dataset, batch_size=64, drop_last=True)

for data in dataloader:
    imgs, targets = data
    # print(imgs.shape)
    # input_rs = torch.reshape(imgs, (1, 1, 1, -1))
    input_rs = torch.flatten(imgs)
    print(input_rs.shape)
    output = demo(input_rs)
    print(output.shape)

