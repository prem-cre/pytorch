import torch

# x= torch.rand(3,requires_grad=True)
# print(x)
#
# y=x+2
# print(y)
# z=y*y*2
# z=z.mean()
# print(z)
#
# z.backward()
# print(x.grad)

# tips to not print gradn

# x=torch.rand(3,requires_grad=True)
# print(x)

# steps
# x.requires_grad_(False)
# print(x)
#
# y=x.detach()
# print(y)
#
# with torch.no_grad():
#     y=x+2
#     print(y)


# weights = torch.ones(4,requires_grad=True)

# for epoch in range(3):
#     model_output= (weights*3).sum()
#     model_output.backward()
#     print(weights.grad)
#     # weights.grad.zero_()






import torch

weights = torch.ones(4, requires_grad=True)
optimizer = torch.optim.SGD([weights], lr=0.01)  # Pass the parameters to optimize as a list

# Perform optimization step
optimizer.step()

# Zero the gradients after updating
optimizer.zero_grad()






# ************  simple example using the Adam optimizer in PyTorch
import torch

# Create a tensor with gradients enabled
weights = torch.ones(4, requires_grad=True)

# Set up the optimizer
optimizer = torch.optim.Adam([weights], lr=0.01)

# Dummy target and input for loss computation
target = torch.zeros(4)
input = torch.ones(4)

# Define a simple loss function (Mean Squared Error)
loss_fn = torch.nn.MSELoss()

# Forward pass: compute predicted y
pred = weights * input

# Compute and print loss
loss = loss_fn(pred, target)
print(f'Loss before optimization: {loss.item()}')

# Backward pass: compute gradient of the loss with respect to weights
loss.backward()

# Perform optimization step
optimizer.step()

# Zero the gradients after updating
optimizer.zero_grad()

# Compute and print loss after optimization
pred = weights * input
loss = loss_fn(pred, target)
print(f'Loss after optimization: {loss.item()}')









