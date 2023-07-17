import torch
from torch import nn
class Net(nn.Module):
    def __init__(self, dims, learning_rate, optimizer): #dims = [774,500,500,100]
        super().__init__()
        self.layers = []
        self.label_forward_layers = []
        for d in range(len(dims) - 1):  
            self.layers += [Layer(dims[d], dims[d + 1], learning_rate=learning_rate, optimizer=optimizer).cuda()]  

        for d in range(len(dims) -1):
            self.label_forward_layers += [Layer(12, dims[d + 1], learning_rate=learning_rate, optimizer=optimizer).cuda()]

        self.opt = []
        for d in range(len(dims)-1):
            params = list(self.layers[d].parameters()) + list(self.label_forward_layers[d].parameters())
            self.opt.append(optimizer(params,lr=learning_rate))

        self.img_forward_vec = []
        self.label_forward_vec_pos = []
        self.label_forward_vec_neg = []
    
    def get_goodness(self, x, y):
        self.img_forward_vec = []  # 반복마다 초기화
        self.label_forward_vec = []
        goodness_per = []
        for imgforwardlayers in self.layers:
            x = imgforwardlayers(x)
            self.img_forward_vec.append(x)

        for labelforwardlayers in self.label_forward_layers:
            self.label_forward_vec.append(labelforwardlayers(y))
        goodness = []
        for i in range(len(self.label_forward_vec)):
            vec = self.img_forward_vec[i] + self.label_forward_vec[i]

            goodness += [vec.pow(2).mean(1)]
        total_goodness = sum(goodness).unsqueeze(1)
        self.img_forward_vec = []  # 반복마다 초기화
        self.label_forward_vec = []
        return total_goodness

        

    def train(self, x, y_pos, y_neg):
        self.img_forward_vec = []  # 반복마다 초기화
        self.label_forward_vec_pos = []  # 반복마다 초기화
        self.label_forward_vec_neg = []  # 반복마다 초기화

        for imgforwardlayers in self.layers:
            x = imgforwardlayers(x)
            self.img_forward_vec.append(x)

        for labelforwardlayers in self.label_forward_layers:
            self.label_forward_vec_pos.append(labelforwardlayers(y_pos))
            self.label_forward_vec_neg.append(labelforwardlayers(y_neg))

        for i in range(len(self.label_forward_vec_pos)):
            pos_vec = self.img_forward_vec[i] + self.label_forward_vec_pos[i]
            neg_vec = self.img_forward_vec[i] + self.label_forward_vec_neg[i]

            g_pos = pos_vec.pow(2).mean(1)  
            g_neg = neg_vec.pow(2).mean(1)

            loss = torch.log(1 + torch.exp(torch.cat([-g_pos + 2.0, g_neg - 2.0]))).mean()
            
            self.opt[i].zero_grad()
            loss.backward(retain_graph=True)  # 그래프 보존 옵션 추가
            self.opt[i].step()

        self.img_forward_vec = []  # 반복마다 초기화
        self.label_forward_vec_pos = []  # 반복마다 초기화
        self.label_forward_vec_neg = []  # 반복마다 초기화
            


class Layer(nn.Linear):
    def __init__(self, in_features, out_features, learning_rate, optimizer,
                 bias=True, device=None, dtype=None):
        super().__init__(in_features, out_features, bias, device, dtype)
        self.relu = torch.nn.ReLU()
        self.opt = optimizer(self.parameters(), lr=learning_rate)
        self.threshold = 2.0
    def forward(self, x):
        x_direction = x / (x.norm(2, 1, keepdim=True) + 1e-4)  
        #x_normalized = x / (x.norm(2, 1, keepdim=True) + 1e-4)
        #x_direction = x_normalized.clone()  # Create a copy of the tensor
        return self.relu(torch.mm(x_direction, self.weight.T) + self.bias.unsqueeze(0))  
    def train(self, loss):
        self.opt.zero_grad()
        
        # Make a copy of the loss tensor
        loss_copy = loss.clone()
        
        # Perform backward pass on the copied loss tensor
        loss_copy.backward(retain_graph=True)
        
        self.opt.step()