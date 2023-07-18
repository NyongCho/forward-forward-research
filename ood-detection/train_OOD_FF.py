import torch
from torch import nn 
import time
import torchvision.transforms as transforms
import os
from torch.utils.data import Dataset
from GPUtil import showUtilization as gpu_usage

def train(dataloader, progress, oodmodel):
    starttime=time.time()
    num_batches_train=100
    for i, (features, y_pos, y_neg) in enumerate(dataloader):
        features, y_pos, y_neg = features.to(device), y_pos.to(device), y_neg.to(device)
        oodmodel.train(features, y_pos, y_neg)

        if i%num_batches_train==0:
            goodness = oodmodel.get_goodness(features,y_pos)
            print(f"positive g : {torch.mean(goodness,dim=0)}")
            goodness = oodmodel.get_goodness(features,y_neg)
            print(f"negative g : {torch.mean(goodness,dim=0)}")
            print(f"{time.time()-starttime} times taken")
            starttime=time.time()


        
def validation(dataloader, progress, oodmodel):
    starttime=time.time()
    positive_goodness = []
    negative_goodness = []
    correct = 0
    for i, (features, y_pos, y_neg) in enumerate(dataloader):
        features, y_pos, y_neg = features.to(device), y_pos.to(device), y_neg.to(device)
        goodness = oodmodel.get_goodness(features,y_pos)
        correct += (torch.sigmoid(goodness-2)>=0.5).float().sum()
        positive_goodness.append(goodness)
        goodness = oodmodel.get_goodness(features,y_neg)
        correct += (torch.sigmoid(goodness-2)<0.5).float().sum()
        negative_goodness.append(goodness)
    correct /= (2*len(dataloader.dataset))
    print(correct)
    return torch.cat(positive_goodness,dim=0), torch.cat(negative_goodness,dim=0)

    
def get_features_and_labels(dataloader):
    features = []
    outputs = []
    
    with torch.no_grad():
        for batch,(X,y) in enumerate(dataloader):
            X = X.to(device)
            feature, output = model.get_feature_and_output(X) # [batch_size, 512], [batch_size, 12]
            features.append(feature)
            output = F.softmax(output, dim=1)
            outputs.append(output)
        
        features = torch.cat(features,dim=0)
        outputs = torch.cat(outputs,dim=0)
    return features, outputs



def start_training_and_validation():
    try:
        os.mkdir("./"+trainingmode)
    except:
        print("the directory is already exist.")
    
    print("get train features and outputs.......")
    starttime = time.time()
    train_features, train_ouptuts = get_features_and_labels(train_dataloader)
    print(f"done, {time.time()-starttime} times taken")
    print("get test features and outputs.......")
    starttime = time.time()
    test_features, test_outputs = get_features_and_labels(val_dataloader)
    print(f"done, {time.time()-starttime} times taken")
    print("make dataloader.......")
    dataset_train = dataset_features_outputs(features=train_features,outputs=train_ouptuts)
    dataset_test = dataset_features_outputs(features=test_features,outputs=test_outputs)
    dataloader_train = DataLoader(dataset_train,batch_size = 512, shuffle=True)
    dataloader_test = DataLoader(dataset_test,batch_size=512,shuffle=False)
    del train_features, train_ouptuts, test_features, test_outputs
    torch.cuda.empty_cache()
    print("done")
    for t in range(epochs):
        csvname = trainingmode + '/test_results_softmax.csv'
        f = open(csvname,"a")
        epoch_start_time = time.time()
        print(f"epoch {t+1}\n---------------------------------------------")
        train(dataloader=dataloader_train,progress=t+1,oodmodel=OODMODEL)

        pos_g, neg_g = validation(dataloader=dataloader_test,progress=t+1,oodmodel=OODMODEL)
        print(pos_g, neg_g)
        print('End of epoch %d / %d \t Time Taken: %d sec' % (t+1, epochs , time.time() - epoch_start_time))
        save_suffix = trainingmode + '/softmax_epoch_%d.pth' % (t+1)
        torch.save(model.state_dict(),save_suffix)
    
def main():
    global device
    global model
    global optimizer
    global learning_rate
    global OODMODEL
    model = ResNetModel().resnet18().to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate)
    checkpoint_path = "results/relu_CElossLM/epoch_33.pth" 
    weights = torch.load(checkpoint_path, map_location=torch.device('cuda'))
    model.load_state_dict(weights)
    OODMODEL = OOD_ff_model.Net(dims = [512, 500], learning_rate=learning_rate, optimizer=torch.optim.Adam)
    start_training_and_validation()

class dataset_features_outputs(Dataset):
    def __init__(self,features,outputs):
        self.features = features.clone().detach().cpu()
        self.outputs = outputs.clone().detach().cpu()

    def __len__(self):
        return self.outputs.shape[0]
    
    def __getitem__(self,idx):
        feature = self.features[idx]
        output = self.outputs[idx]

        neg_output = torch.flip(output,dims = [-1])
        return feature, output, neg_output

if __name__ == '__main__':
   # from torchinfo import summary
    from resnet import ResNetModel
    from datasets import training_data,val_data
    from torch.utils.data import DataLoader
    from CustomLoss import *
    import modeldummy
    import OOD_ff_model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using {device} device")
    num_classes = 12
    learning_rate = 0.03
    train_batch_size = 64
    test_batch_size = 64
    epochs = 65
    train_dataloader = DataLoader(training_data, batch_size=train_batch_size, shuffle=True,num_workers=4,pin_memory=True,prefetch_factor=2)
    val_dataloader = DataLoader(val_data,batch_size=test_batch_size,shuffle=True,num_workers=2)
    trainingmode = 'OOD_FF_relu_resnet18_CEL_LM_33epoch'
    print(f"OOD detecting algorithm, model : {trainingmode}")
    main()


