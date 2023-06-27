import torch
import torch.nn as nn
from tqdm import tqdm
from torch.optim import Adam
from torchvision.datasets import MNIST
from torchvision.transforms import Compose, ToTensor, Normalize, Lambda
from torch.utils.data import DataLoader
import time
import numpy as np
import matplotlib.pyplot as plt


def get_negative_label(label):
    neg_label = []
    for i in range(label.shape[0]):
        arr = torch.arange(10)
        index = arr != label[i]  # 조건을 만족하는 인덱스 선택
        new_arr = torch.masked_select(arr, index)

        random_indices = torch.randperm(new_arr.size(0))  # 랜덤한 인덱스 생성
        random_elements = new_arr[random_indices]  # 랜덤한 원소 선택
        neg_label.append(random_elements[0])

    return torch.tensor(neg_label)


def visualize_sample(data, name='', idx=0):
    reshaped = data[idx].cpu().reshape(28, 28)
    plt.figure(figsize=(4, 4))
    plt.title(name)
    plt.imshow(reshaped, cmap="gray")
    plt.show()


def overlay_y_on_x(x, y):
    """Replace the first 10 pixels of data [x] with one-hot-encoded label [y]
    """
    x_ = x.clone()
    x_[:, :10] *= 0.0
    x_[range(x.shape[0]), y] = x.max()
    return x_


def BP_train(model, input, target, criterion, optimizer):
    model.train()
    output = model(input)  # output = torch.size([50000, 10])
    loss = criterion(output, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    pred = torch.argmax(output, dim=1)  # pred = torch.size([50000])

    del output, pred
    torch.cuda.empty_cache()


def BP_test(model, input, target, criterion):
    model.eval()
    with torch.no_grad():
        output = model(input)  # output = torch.size([50000, 10])
        pred = torch.argmax(output, dim=1)  # pred = torch.size([50000])
        loss = criterion(output, target)
        correct_rate = pred.eq(target).float().mean().item()  # y = torch.size([50000])

    del output, pred
    torch.cuda.empty_cache()
    return correct_rate, loss.item()


def FF2_train(model, pos, neg):
    model.train(pos, neg)


def FF2_test(model, x, y):
    with torch.no_grad():
        correct_rate= model.predict(x)
        for i in range(3):
            correct_rate[i] = correct_rate[i].eq(y).float().mean().item()

    return correct_rate


def BP_main(num_epochs=1000, learning_rate=0.03):
    from BP_FF2_model import MLP_BP

    model_bp = MLP_BP().cuda()  # 역전파용 모델 생성
    criterion = nn.CrossEntropyLoss()
    optim = torch.optim.Adam(params=model_bp.parameters(), lr=learning_rate)
    train_loss = []
    test_loss = []
    train_correct_rate = []
    test_correct_rate = []
    for i in tqdm(range(num_epochs)):
        x_tr_gpu, y_tr_gpu = x_tr.cuda(), y_tr.cuda()  # train data: x와 y gpu로 보내기
        BP_train(model=model_bp, input=x_tr_gpu, target=y_tr_gpu, criterion=criterion, optimizer=optim)
        cr, loss = BP_test(model=model_bp, input=x_tr_gpu, target=y_tr_gpu, criterion=criterion)
        train_correct_rate.append(torch.tensor([cr]))
        train_loss.append(torch.tensor([loss]))
        del x_tr_gpu, y_tr_gpu  # train 끝난 후 gpu에 있는 train 데이터 삭제
        torch.cuda.empty_cache()

        x_te_gpu, y_te_gpu = x_te.cuda(), y_te.cuda()  # test data : x와 y gpu로 보내기
        cr, loss = BP_test(model=model_bp, input=x_te_gpu, target=y_te_gpu, criterion=criterion)
        test_correct_rate.append(torch.tensor([cr]))
        test_loss.append(torch.tensor([loss]))
        del x_te_gpu, y_te_gpu  # test 끝난 후 gpu에 있는 test 데이터 삭제
        torch.cuda.empty_cache()

    train_correct_rate = torch.cat(train_correct_rate, dim=0)
    train_loss = torch.cat(train_loss, dim=0)
    test_correct_rate = torch.cat(test_correct_rate, dim=0)
    test_loss = torch.cat(test_loss, dim=0)

    return train_correct_rate, train_loss, test_correct_rate, test_loss


def FF2_main(num_epochs=1000, learning_rate=0.03):
    from BP_FF2_model import Net

    optim = torch.optim.Adam
    model_FF2 = Net([784, 500, 500, 1], learning_rate=learning_rate, optimizer=optim).cuda()  # 역전파용 모델 생성

    # train data : positive데이터와 negative 데이터 생성
    x_pos_tr = overlay_y_on_x(x_tr, y_tr)
    neg_label = get_negative_label(y_tr)
    x_neg_tr = overlay_y_on_x(x_tr, neg_label)
    for data, name in zip([x_tr, x_pos_tr, x_neg_tr], ['orig', 'pos', 'neg']):
        visualize_sample(data, name)
    # train_loss = []
    # test_loss = []
    train_correct_rate = []
    test_correct_rate = []

    for i in tqdm(range(num_epochs)):
        pos_tr_gpu, neg_tr_gpu = x_pos_tr.cuda(), x_neg_tr.cuda()
        FF2_train(model=model_FF2, pos=pos_tr_gpu, neg=neg_tr_gpu)
        del pos_tr_gpu, neg_tr_gpu  # train 끝난 후 gpu에 있는 train 데이터 삭제
        torch.cuda.empty_cache()

        x_tr_gpu, y_tr_gpu = x_tr.cuda(), y_tr.cuda()
        cr = FF2_test(model=model_FF2, x=x_tr_gpu, y=y_tr_gpu)

        del x_tr_gpu, y_tr_gpu  # train 끝난 후 gpu에 있는 train 데이터 삭제
        torch.cuda.empty_cache()
        train_correct_rate.append(cr)

        x_te_gpu, y_te_gpu = x_te.cuda(), y_te.cuda()
        cr = FF2_test(model=model_FF2, x=x_te_gpu, y=y_te_gpu)
        del x_te_gpu, y_te_gpu  # train 끝난 후 gpu에 있는 train 데이터 삭제
        torch.cuda.empty_cache()
        test_correct_rate.append(cr)

    print(train_correct_rate)
    print(test_correct_rate)
    # train_correct_rate = torch.cat(train_correct_rate)
    # test_correct_rate = torch.cat(test_correct_rate)
    return train_correct_rate, test_correct_rate


if __name__ == "__main__":
    import MNIST_LOADER
    from GPUtil import showUtilization as gpu_usage
    import os

    # torch.manual_seed(1234)

    # 훈련 및 테스트 내역 저장할 디렉토리 생성
    history_dir = "BPvsFF2"
    try:
        os.mkdir(history_dir)
    except:
        print("The directory already exists")

    num_epochs = 1000
    train_loader, test_loader = MNIST_LOADER.MNIST_loaders(train_batch_size=50000, test_batch_size=10000)
    x_tr, y_tr = next(iter(train_loader))  # train data: x와 y 불러오기(train)
    x_te, y_te = next(iter(test_loader))  # test data : x와 y 불러오기(train)

    # BP_train_correct_rate, BP_train_loss, BP_test_correct_rate, BP_test_loss = BP_main(num_epochs=num_epochs, learning_rate=0.03)
    # BP_train_correct_rate, BP_train_loss, BP_test_correct_rate, BP_test_loss = BP_train_correct_rate.cpu().numpy(), BP_train_loss.cpu().numpy(), BP_test_correct_rate.cpu().numpy(), BP_test_loss.cpu().numpy()
    # np.save(history_dir + "/BP_train_correct_rate.npy", BP_train_correct_rate)
    # np.save(history_dir + "/BP_train_loss.npy", BP_train_loss)
    # np.save(history_dir + "/BP_test_correct_rate.npy", BP_test_correct_rate)
    # np.save(history_dir + "/BP_test_loss.npy", BP_test_loss)

    FF2_train_correct_rate, FF2_test_correct_rate = FF2_main(num_epochs=num_epochs, learning_rate=0.03)
    # FF2_train_correct_rate, FF2_test_correct_rate = FF2_train_correct_rate.cpu().numpy(), FF2_test_correct_rate.cpu().numpy()
    # np.save(history_dir + "/FF2_train_correct_rate.npy", FF2_train_correct_rate)
    # np.save(history_dir + "/FF2_test_correct_rate.npy", FF2_test_correct_rate)

    x = range(1, num_epochs + 1)

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    for i in range(3):
        plt.plot(x, np.array(FF2_test_correct_rate).T[i])
    plt.title("TEST")
    plt.legend(["FF2_layer1","FF2_layer2","FF2_layer3"])
    plt.xlabel("epochs")
    plt.ylabel("test_correct_rate")

    plt.subplot(1, 2, 2)
    for i in range(3):
        plt.plot(x, np.array(FF2_train_correct_rate).T[i])
    plt.title("TRAIN")
    plt.legend(["FF2_layer1","FF2_layer2","FF2_layer3"])
    plt.xlabel("epochs")
    plt.ylabel("train_correct_rate")

    plt.tight_layout()
    plt.show()