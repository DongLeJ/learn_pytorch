# 模型的保存

import torch
from torch import nn
import torchvision

vgg16 = torchvision.models.vgg16(weights=None)

# 保存方式1：保存模型结构和参数
torch.save(vgg16, "model/model_save/vgg16_method1.pth")

# 保存方式2：保存模型参数
torch.save(vgg16.state_dict(), "model/model_save/vgg16_method2.pth")


class Demo(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3)

    def forward(self, x):
        x = self.conv(x)
        return x

demo = Demo()
torch.save(demo, "model/model_save/demo_method.pth")

