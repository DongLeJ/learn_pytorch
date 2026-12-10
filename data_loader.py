import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# 准备的测试集
test_set = torchvision.datasets.CIFAR10(
    "./dataset/cifar10_data", train=False, transform=torchvision.transforms.ToTensor()
)

test_loader = DataLoader(
    dataset=test_set, batch_size=64, shuffle=True, num_workers=0, drop_last=True
)

# 测试数据集中的第一张图片及target
img, target = test_set[0]
print(img.shape)
print(target)

writer = SummaryWriter("logs/dataloader")
step = 0

for epoch in range(2):
    step = 0
    for data in test_loader:
        imgs, targets = data
        # print(imgs.shape)
        # print(targets)
        writer.add_images("Epoch:{}".format(epoch), imgs, step)
        step += 1

writer.close()
