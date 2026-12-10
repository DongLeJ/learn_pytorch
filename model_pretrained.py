from torch import nn
import torchvision
from torchvision.models.vgg import VGG16_Weights

vgg16_false = torchvision.models.vgg16(weights=None)
vgg16_true = torchvision.models.vgg16(weights=VGG16_Weights.DEFAULT)

train_data = torchvision.datasets.CIFAR10(
    "./dataset/cifar10_data",
    train=True,
    transform=torchvision.transforms.ToTensor(),
    download=True,
)

vgg16_true.classifier.add_module("add_linear", nn.Linear(1000, 10))
print(vgg16_true)

print(vgg16_false)
vgg16_false.classifier[6] = nn.Linear(4096, 10)
print(vgg16_false)
