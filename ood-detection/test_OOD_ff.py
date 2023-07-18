import torch
from torch import nn 
import time
import torchvision.transforms as transforms
import os
from torch.utils.data import Dataset
from GPUtil import showUtilization as gpu_usage
import torch.nn.functional as F

def start_ood_detection(dataloader):
    model.eval()
    data_cnt = 0
    OOD_cnt = 0
    ff_OOD_cnt = 0
    co_OOD_cnt = 0
    with torch.no_grad():
        for batch,X in enumerate(dataloader):
            if ((batch+1)%50==0):
                print(f"{(batch+1)} batch")
            if batch==1000:
                break
            X = X.to(device)
            feature, output = model.get_feature_and_output(X) # torch.Size([batch_size, 12])
            output_softmax = F.softmax(output,dim=1) 
            predicted_index = torch.argmax(output_softmax,dim=1) # torch.Size([16,1])
            confidence = torch.gather(output_softmax, 1, predicted_index.view(-1, 1))  # torch.Size([16, 1])
            data_cnt += len(X)
            OOD_cnt += (confidence < 0.5).sum().item()

            goodness = oodmodel.get_goodness(feature,output)
            ff_OOD_cnt += (torch.sigmoid(goodness-2)<0.5).float().sum()

            co_OOD_cnt += ((torch.sigmoid(goodness-2)<0.5) or (confidence < 0.5)).float().sum()


    return OOD_cnt, data_cnt, ff_OOD_cnt, co_OOD_cnt

def record(dataloader):
    global model
    global oodmodel
    start_time = time.time()
    f = open(csvname,"a")
    OOD_cnt,data_cnt, ff_OOD_cnt, co_OOD_cnt = start_ood_detection(dataloader=dataloader)
    OOD_detected_ratio = OOD_cnt/data_cnt
    ff_OOD_detected_ratio = ff_OOD_cnt/data_cnt
    co_OOD_detected_ratio = co_OOD_cnt/data_cnt
    print(f"OOD detected ratio : {OOD_detected_ratio}")
    f.writelines(["\nmodel : ",resnet_checkpoint_path, "oodmodel : ",ood_ff_model_checkpoint_path," tested data : ",str(data_cnt), " confidence detected data : ",str(OOD_cnt), " ff detected data : ", str(ff_OOD_cnt), " co detected data : ", str(co_OOD_cnt)," confidence OOD detected ratio : ",str(OOD_detected_ratio), " ff OOD detected ratio : ",str(ff_OOD_detected_ratio), " co OOD detected ratio : ",str(co_OOD_detected_ratio)])
    f.close()
    print(f"{time.time() - start_time} times taken")

def main(val_dataloader):
    global device
    global model
    global oodmodel
    model =  ResNetModel().resnet18().to(device)
    weights = torch.load(resnet_checkpoint_path, map_location=torch.device('cuda'))
    model.load_state_dict(weights)

    oodmodel =  OOD_ff_model.Net(dims = [512,500],learning_rate=0.03,optimizer=torch.optim.Adam)
    oodweights = torch.load(ood_ff_model_checkpoint_path, map_location=torch.device('cuda'))
    oodmodel.load_state_dict(weights)
    print(f"Using {device} device")
    record(dataloader=val_dataloader)

if __name__ == '__main__':
   # from torchinfo import summary
    from resnet import ResNetModel
    from torch.utils.data import DataLoader
    import OOD_ff_model
    from datasets_OOD import *
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_classes = 12
    test_batch_size = 64
    val_dataloader = DataLoader(dataset=val_data,batch_size= test_batch_size,shuffle=False,pin_memory=True,num_workers=2,prefetch_factor=2)
    resnet_checkpoint_path = "results/relu_CElossLM/epoch_33.pth"
    ood_ff_model_checkpoint_path = "OOD_FF_relu_resnet18_CEL_LM_33epoch\epoch_65.pth"
    csvname = "OOD_FF_relu_resnet18_CEL_LM_33epoch\epoch_65.csv"
    main(val_dataloader=val_dataloader)

