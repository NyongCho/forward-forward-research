import torch
from torch import nn
from torch.optim import Adam


class MLP_BP(nn.Module):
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


class Net(nn.Module):

    def __init__(self, dims, learning_rate, optimizer):
        super().__init__()
        self.dims = dims
        self.layers = []
        for d in range(len(dims) - 1):
            self.layers += [Layer(dims[d], dims[d + 1], learning_rate=learning_rate, optimizer=optimizer).cuda()]

    def overlay_y_on_x(self, x, y):
        x_ = x.clone()
        x_[:, :10] *= 0.0
        x_[range(x.shape[0]), y] = x.max()
        return x_

    def predict(self, x):
        number_of_layers = len(self.dims) - 1
        goodness_per_label_list = []
        for k in range(number_of_layers):
            goodness_per_label = []
            loss = []
            for label in range(10):
                h = self.overlay_y_on_x(x, label)
                goodness = []
                for i,layer in enumerate(self.layers):
                    h = layer(h)
                    if i == k:
                        goodness += [h.pow(2).mean(1)]
                    # loss
                goodness += [h.pow(2).mean(1)]
                goodness_per_label += [sum(goodness).unsqueeze(1)]
            goodness_per_label = torch.cat(goodness_per_label, 1)
            goodness_per_label_list.append(goodness_per_label.argmax(1))

        return goodness_per_label_list

    def train(self, x_pos, x_neg):
        h_pos, h_neg = x_pos, x_neg
        for i, layer in enumerate(self.layers):
            h_pos, h_neg = layer.train(h_pos, h_neg)


class Layer(nn.Linear):
    def __init__(self, in_features, out_features, learning_rate, optimizer,
                 bias=True, device=None, dtype=None):
        super().__init__(in_features, out_features, bias, device, dtype)
        self.relu = torch.nn.ReLU()
        # self.opt = Adam(self.parameters(), lr=0.03)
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