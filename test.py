from PIL import Image
from torch import nn
import torch
import torchvision

img_path = "./image/airplane.png"
img = Image.open(img_path)
# print(img)
img = img.convert("RGB")
tf = torchvision.transforms.Compose(
    [torchvision.transforms.Resize((32, 32)), torchvision.transforms.ToTensor()]
)
img_tensor = tf(img)
# print(img_tensor.shape)  # type: ignore


# 加载网络模型
class Demo(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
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
        x = self.model(x)
        return x


model = torch.load("./model/demo_191.pth", weights_only=False)
# print(model)
img_tensor = torch.reshape(img_tensor, (1, 3, 32, 32))  # type: ignore
# print(img_tensor.shape)
img_tensor = img_tensor.to("cuda")
model.eval()
with torch.no_grad():
    output = model(img_tensor)
print(output)
print(output.argmax(1))
