import cv2
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter

img_path = "dataset/hymenoptera_data/train/ants/0013035.jpg"
img_cv = cv2.imread(img_path)
print(type(img_cv))

writer = SummaryWriter("logs")

tensor_tf = transforms.ToTensor()
tensor_img = tensor_tf(img_cv)
print(tensor_img)

writer.add_image("Tensor_img", tensor_img)
writer.close()
