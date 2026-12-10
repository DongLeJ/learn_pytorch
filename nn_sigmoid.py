import torchvision
from torch import nn
from torch.nn import Sigmoid
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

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
        self.sigmoid1 = Sigmoid()

    def forward(self, input):
        output = self.sigmoid1(input)
        return output


demo = Demo()
writer = SummaryWriter("logs/sigmoid")
step = 0

for data in dataloader:
    imgs, targets = data
    writer.add_images("input", imgs, step)
    output = demo(imgs)
    writer.add_images("output", output, step)
    step += 1

writer.close()
