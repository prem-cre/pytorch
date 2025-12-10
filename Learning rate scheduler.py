import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lr_scheduler

lr = 0.1
model = nn.Linear(10,1)

optimizer =torch.optim.Adam(model.parameters(),lr=lr)

lambda1 = lambda epoch:epoch/10
scheduler = lr_scheduler.LambdaLR(optimizer,lambda1)            # LambdaR increases uni tby unit or use multiplicativeLR
                                                                                # to get lr as multiplicative lr

print(optimizer.state_dict())
for epoch in range (5):
    #loss backward
    optimizer.step()
    # validate(...)
    scheduler.step()
    print(optimizer.state_dict()['param_groups'][0]['lr'])

############
### StepLR (optimizer,step_size=30,gamma)               # if lr is 0.5 it becomes 0.05 then 0.005 then 0.0005 ....
#########
### MultiStepLR(optimizer,milestone=[30,80] ,gamma=0.1)         #for epoch 30 it uses gamma and uses it for epoch 80 and..
###########
#ExponentialLR(optimizer,gamma,last_epoch=-1,verbose=False)
#########
### ReduceLROnPlateau(optimizer,mode='min,factor=0.1,patience=10,threshold=0.0001,threshold_mode='rel
# ,cooldown=0,min_lr=0eps=1e-08,verbose=False)


# refeer dfocumentation for more LRS

























