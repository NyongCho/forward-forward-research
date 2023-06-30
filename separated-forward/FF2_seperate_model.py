import torch
from torch import nn


class Net(nn.Module):

    def __init__(self, dims, learning_rate, optimizer):  # dims = [774,500,500,100]
        super().__init__()
        self.layers = []
        self.label_forward_layers = []
        for d in range(len(dims) - 1):
            self.layers += [Layer(dims[d], dims[d + 1], learning_rate=learning_rate, optimizer=optimizer).cuda()]

        for d in range(len(dims) - 1):
            self.label_forward_layers += [
                Layer(10, dims[d + 1], learning_rate=learning_rate, optimizer=optimizer).cuda()]

        self.img_forward_vec = []
        self.label_forward_vec_pos = []
        self.label_forward_vec_neg = []

    def predict(self, x):
        goodness_per_label = []
        x_c = x
        x_shape = x.shape[0]
        for layer in self.layers:
            x_c = layer(x_c)
            self.img_forward_vec.append(x_c)
        for label in range(10):
            y = torch.zeros((x_shape, 10))
            y[torch.arange(x_shape), label] = 1
            y = y.cuda()
            goodness = []
            for i, label_layer in enumerate(self.label_forward_layers):
                h_label = label_layer(y)
                h = h_label + self.img_forward_vec[i]
                goodness += [h.pow(2).mean(1)]
            goodness_per_label += [sum(goodness).unsqueeze(1)]
        goodness_per_label = torch.cat(goodness_per_label,1)
        self.img_forward_vec = []
        return goodness_per_label.argmax(1)

    def train(self, x ,y_pos, y_neg):
        h = x
        for layer, label_layer in zip(self.layers, self.label_forward_layers):
            h = layer(h)
            self.img_forward_vec.append(h)
            self.label_forward_vec_pos.append(label_layer(y_pos))
            self.label_forward_vec_neg.append(label_layer(y_neg))

        for i, (layer, label_layer) in enumerate(zip(self.layers, self.label_forward_layers)):
            h_pos = self.img_forward_vec[i] + self.label_forward_vec_pos[i]
            h_neg = self.img_forward_vec[i] + self.label_forward_vec_neg[i]
            g_pos = h_pos.pow(2).mean(1)
            g_neg = h_neg.pow(2).mean(1)

            loss = torch.log(1 + torch.exp(torch.cat([- g_pos + 2.0, g_neg - 2.0]))).mean()
            layer.opt.zero_grad()
            label_layer.opt.zero_grad()
            loss.backward(retain_graph=True)
            layer.opt.step()
            label_layer.opt.step()

        self.img_forward_vec = []
        self.label_forward_vec_pos = []
        self.label_forward_vec_neg = []


class Layer(nn.Linear):
    def __init__(self, in_features, out_features, learning_rate, optimizer,
                 bias=True, device=None, dtype=None):
        super().__init__(in_features, out_features, bias, device, dtype)
        self.relu = torch.nn.ReLU()
        self.opt = optimizer(self.parameters(), lr=learning_rate)
        self.threshold = 2.0
        self.num_epochs = 1000

    def forward(self, x):
        x_direction = x / (x.norm(2, 1, keepdim=True) + 1e-4)

        return self.relu(torch.mm(x_direction, self.weight.T) + self.bias.unsqueeze(0))


