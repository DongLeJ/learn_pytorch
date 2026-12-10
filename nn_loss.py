import torch
from torch.nn import CrossEntropyLoss, L1Loss, MSELoss

inputs = torch.tensor([1, 2, 3], dtype=torch.float32)
targets = torch.tensor([1, 2, 5], dtype=torch.float32)

inputs_rs = torch.reshape(inputs, (1, 1, 1, 3))
targets_rs = torch.reshape(targets, (1, 1, 1, 3))

loss = L1Loss()
result = loss(inputs_rs, targets_rs)
print(result)

loss_mse = MSELoss()
result_mse = loss_mse(inputs_rs, targets_rs)
print(result_mse)

x = torch.tensor([0.1, 0.2, 0.3])
y = torch.tensor([1])
x = torch.reshape(x, (1, 3))
loss_cross = CrossEntropyLoss()
result_cross = loss_cross(x, y)
print(result_cross)
