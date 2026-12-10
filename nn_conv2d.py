import torch
import torchvision
from torch import nn
from torch.nn import Conv2d
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

dataset = torchvision.datasets.CIFAR10(
    "./dataset/cifar10_data",
    train=False,
    transform=torchvision.transforms.ToTensor(),
    download=True,
)

dataloader = DataLoader(dataset, batch_size=64)


class Demo(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = Conv2d(
            in_channels=3, out_channels=6, kernel_size=3, stride=1, padding=0
        )

    def forward(self, x):
        x = self.conv1(x)
        return x


demo = Demo()
# print(demo)

writer = SummaryWriter("logs/nn_conv2d")

step = 0
for data in dataloader:
    imgs, target = data
    output = demo(imgs)
    print(imgs.shape)
    print(output.shape)
    # torch.Size([64, 3, 32, 32])
    writer.add_images("inputs", imgs, step)
    # torch.Size([64, 6, 30, 30])
    # -1 是一个占位符，表示让 Pytorch 自动计算该维度的大小
    output_rs = torch.reshape(output, (-1, 3, 30, 30))
    writer.add_images("outputs", output_rs, step)
    step += 1

writer.close()
