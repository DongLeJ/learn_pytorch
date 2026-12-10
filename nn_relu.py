import torch
from torch import nn
from torch.nn import ReLU

input = torch.tensor([[1, -0.5], [-1, 3]])
input_rs = torch.reshape(input, (-1, 1, 2, 2))


class Demo(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu1 = ReLU()

    def forward(self, input):
        output = self.relu1(input)
        return output

demo = Demo()
output = demo(input_rs)
print(output)
