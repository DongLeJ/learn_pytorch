import torch
from torch import nn
import torchvision

model1 = torch.load("vgg16_method1.pth", weights_only=False)
# print(model1)

vgg16 = torchvision.models.vgg16(weights=None)
vgg16.load_state_dict(torch.load("vgg16_method2.pth"))
# print(vgg16)

# 陷阱
class Demo(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3)

    def forward(self, x):
        x = self.conv(x)
        return x
model = torch.load("demo_method.pth", weights_only=False)
print(model)
