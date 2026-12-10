import torchvision
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("logs/cifar10")

dataset_tf = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])

# 下载训练集
train_set = torchvision.datasets.CIFAR10(
    root="./dataset/cifar10_data", transform=dataset_tf, train=True, download=True
)

# 下载测试集
test_set = torchvision.datasets.CIFAR10(
    root="./dataset/cifar10_data", transform=dataset_tf, train=False, download=True
)

# print(test_set[0])
# print(test_set.classes)

# img, target = test_set[0]
# print(img)
# print(target)
# print(test_set.classes[target])
# img.show()

# print(test_set[0])
for i in range(10):
    img, target = test_set[i]
    writer.add_image("test_set", img, i)

writer.close()
