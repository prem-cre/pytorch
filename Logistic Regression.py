# Design model (input,output size,forward pass)
# construct loss and optimizer
# training loop
#     - forward pass : compute prediction
#     - backward pass : gradients
#     -update weights

import torch
import torch.nn as nn
import  numpy as np
from  sklearn import  datasets
from  sklearn.model_selection import StandardScaler
from  sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 1)  produce data
bc= datasets.load_breast_cancer()
X,y = bc.data,bc.target

n_samples,n_features = X.shape
# print(n_samples,n_features)

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=1234)

#   scale(this will make zero mean and unit variance),should use while logistic regression
sc = StandardScaler()
X_train= sc.fit_transform(X_train)
X_test= sc.transform(X_test)

X_train = torch.from_numpy(X_train.astype(np.float32))
X_test = torch.from_numpy(X_test.astype(np.float32))
y_train = torch.from_numpy(y_train.astype(np.float32))
y_test = torch.from_numpy(y_test.astype(np.float32))

y_train = y_train.view(y_train.shape[0],1)           # reshape our tensor with given size
y_test = y_test.view(y_test.shape[0],1)

class LogisticRegression(nn.Module):
    def __init__(self,n_input_features):
        super(LogisticRegression,self).__init__()
        # define layers
        self.linear = nn.Linear(n_input_features,1)

    def forward(self,x):
        y_predicted = torch.sigmoid(self.linear(x))
        return y_predicted

model = LogisticRegression(n_features)

# loss and optimizer
learning_rate =0.01
criterion = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(),lr = learning_rate)

# training loop
num_epochs = 100
for epoch in range(num_epochs):
    # prediction = forward pass
    y_pred = model(X_train)

    # loss
    loss= criterion(y_train,y_pred)

    # gradients = backward pass
    loss.backward()

    # update weights
    optimizer.step()

    # zero gradients
    optimizer.zero_grad()

    if (epoch+1) % 10 == 0:
        print(f'epoch:{epoch+1},loss = {loss.item():.4f}')

with torch.no_grad():
    y_pred = model(X_test)
    y_pred_cls = y_pred.round()
    acc= y_pred_cls.eq(y_test).sum() / float(y_test.shape[0])
    print(f'accuracy = {acc:.4f}')







