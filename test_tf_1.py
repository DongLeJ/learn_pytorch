from torchvision import transforms
from PIL import Image

# tensor 数据类型
# transforms.ToTensor

# 相对路径：dataset/hymenoptera_data/train/ants/0013035.jpg

img_path = "dataset/hymenoptera_data/train/ants/0013035.jpg"
img = Image.open(img_path)

tensor_trans = transforms.ToTensor()
tensor_img = tensor_trans(img)
print(tensor_img)
