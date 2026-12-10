import torchvision
from torch import nn
from torch.nn import MaxPool2d
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

dataset = torchvision.datasets.CIFAR10(
    "./dataset/cifar10_data",
    train=False,
    download=True,
    transform=torchvision.transforms.ToTensor(),
)

dataloader = DataLoader(dataset, batch_size=64)


class Demo(nn.Module):
    def __init__(self):
        super().__init__()
        self.maxpool1 = MaxPool2d(kernel_size=3, ceil_mode=False)

    def forward(self, input):
        output = self.maxpool1(input)
        return output


demo = Demo()
writer = SummaryWriter("logs/maxpool2d")
step = 0


for data in dataloader:
    imgs, targets = data
    writer.add_images("input", imgs, step)
    output = demo(imgs)
    writer.add_images("output", output, step)
    step = step + 1

writer.close()
