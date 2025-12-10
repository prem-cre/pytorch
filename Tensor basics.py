import torch
import numpy as np

# x= torch.rand(2,2,3)
# x= torch.empty(2,2,3)
# x= torch.ones(2,3,dtype=torch.float16)
# print(x.dtype)
# print(x.size())
# print(x)

# x=torch.tensor([2.5,0.1])
# print(x)
# x= torch.rand(2,2)
# y=torch.rand(2,2)
# z=x+y
# print(x)
# print(y)
# print(z)
# z=torch.add(x,y)
# print(z)
# x= torch.rand(2,2)
# y=torch.rand(2,2)
# y.add_(x)
# print(y)

# x=torch.rand(5,3)
# print(x)
# print(x[1,:])
# print(x[1,1].item())

# x=torch.rand(4,4)
# print(x)
# y=x.view(16)
# y=x.view(-1,8)
# print(y)

# a = torch.ones(5)
# print(a)
# b=a.numpy()
# print(b)
# a.add_(1)
# print(a)
# print(b)
#
# a=np.ones(5)
# print(a)
# b=torch.from_numpy(a)
# a+=1
# print(a)
# print(b)

# if torch.cpu.is_available():
#  device=torch.device('cpu')
#  x = torch.ones(5,device=device)
#  y=torch.ones(5)
#  y=y.to(device)
#  z=x+y
#  z=z.to('cpu')

x = torch.ones(5,requires_grad=True)
print(x)







