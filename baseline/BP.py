import torch
import torchvision.datasets as dsets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.nn as nn
from torchvision.datasets import MNIST
from torchvision.transforms import Compose, ToTensor, Normalize, Lambda
import time

#hyperparameters
learning_rate = 0.03 #learning rate를 parameter에 먼저 선언함*
training_epochs = 1000
batch_size = 50000


## Dataset 설정 ##
#MNIST dataset
#60,000개의 train data, 10,000개의 test data
def MNIST_loaders(train_batch_size=50000, test_batch_size=10000):

    transform = Compose([
        ToTensor(),
        Normalize((0.1307,), (0.3081,)),
        Lambda(lambda x: torch.flatten(x))])

    train_loader = DataLoader(
        MNIST('./data1/', train=True,
              download=True,
              transform=transform),
        batch_size=train_batch_size, shuffle=True)

    test_loader = DataLoader(
        MNIST('./data1/', train=False,
              download=True,
              transform=transform),
        batch_size=test_batch_size, shuffle=False)

    return train_loader, test_loader


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(784, 500, bias=True)
        self.linear2 = nn.Linear(500, 500, bias=True)
        self.linear3 = nn.Linear(500, 10, bias=True)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.linear3(x)
        return x



model = MLP().cuda()

## Cost함수 & Optimizer ##
#비용 함수와 optimizer 정의
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) #gradient descent할 때 adam 활용*


torch.manual_seed(1234)
train_loader, test_loader = MNIST_loaders()
x, y = next(iter(train_loader))
x, y = x.cuda(), y.cuda()
model.train()  
print(x.shape)
print(y.shape)

def train(x, y):
    output = model(x)
    loss = criterion(output,y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

from tqdm import tqdm
starttime=time.time()
for epoch in tqdm(range(training_epochs)):
    train(x,y)
print(f" train : {time.time()-starttime} time taken ")

x = []
y = []
x, y = next(iter(test_loader))
x, y = x.cuda(), y.cuda()



def test(x,y):
    test_len = len(test_loader.dataset)
    correct = 0
    output = model(x)
    pred = torch.argmax(output,dim=1)
    correct = (pred == y).sum()
    acc = correct/test_len
    return acc*100
starttime=time.time()
acc = test(x,y)
print(f" test : {time.time()-starttime} time taken ")

print(f" test acc : {acc} % ")

