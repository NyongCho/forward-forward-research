import torch 
from torch import nn
# 생성기 - BP
class Generator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Generator, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, output_dim),
            nn.Tanh()
        )

    def forward(self, x):
        return self.fc(x)

# 판별기 - FF
class Discriminator(nn.Module):

    def __init__(self, dims, learning_rate, optimizer): 
        super().__init__()
        self.layers = []
        for d in range(len(dims) - 1):  
            self.layers += [Layer(dims[d], dims[d + 1], learning_rate=learning_rate, optimizer=optimizer).cuda()]  

    def overlay_y_on_x(self, x, y):
        x_ = x.clone()
        x_[:, :10] *= 0.0
        x_[range(x.shape[0]), y] = x.max()
        return x_

    def predict(self, x):
        goodness_per_label = []
        loss = []
        for label in range(10):
            h = self.overlay_y_on_x(x, label)
            goodness = []
            for layer in self.layers:
                h = layer(h)
                goodness += [h.pow(2).mean(1)]
                #loss
            goodness_per_label += [sum(goodness).unsqueeze(1)]
        goodness_per_label = torch.cat(goodness_per_label, 1)
        return goodness_per_label.argmax(1)
    
    def get_goodness(self, h):
        goodness = []
        count = 0
        for layer in self.layers:
            h = layer(h)    # torch.Size([64, 500])
            if count!=0:
                goodness += [h.pow(2).mean(1)] # torch.Size([64])
            count+=1
        return sum(goodness)
            

    def train(self, x_pos, x_neg):
        h_pos, h_neg = x_pos, x_neg
        for i, layer in enumerate(self.layers):
            h_pos, h_neg = layer.train(h_pos, h_neg)


class Layer(nn.Linear):
    def __init__(self, in_features, out_features, learning_rate, optimizer,
                 bias=True, device=None, dtype=None):
        super().__init__(in_features, out_features, bias, device, dtype)
        self.relu = torch.nn.ReLU()
        #self.opt = Adam(self.parameters(), lr=0.03)
        self.opt = optimizer(self.parameters(), lr=learning_rate)
        self.threshold = 2.0
        self.num_epochs = 1000

    def forward(self, x):
        x_direction = x / (x.norm(2, 1, keepdim=True) + 1e-4)  

        return self.relu(torch.mm(x_direction, self.weight.T) + self.bias.unsqueeze(0))  

    def train(self, x_pos, x_neg):
        g_pos = self.forward(x_pos).pow(2).mean(1)
        g_neg = self.forward(x_neg).pow(2).mean(1) 
        loss = torch.log(1 + torch.exp(torch.cat([-g_pos + self.threshold, g_neg - self.threshold])))
        loss = loss.mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return self.forward(x_pos).detach(), self.forward(x_neg).detach()
