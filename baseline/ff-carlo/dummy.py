import torch
import numpy as np
from torchvision import transforms

trans = transforms.Compose([transforms.ToTensor()])
narr = np.array([[2,3,4], [5,6,7], [8, 9, 0]])
natt = trans(narr)
print(natt)

#print(torch.stack(natt, dim=0))
natt = natt.view(natt.shape[0], -1)
print(natt)
#x_test.view(x_test.shape[0], -1)
