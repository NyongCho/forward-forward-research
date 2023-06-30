import torch
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

torch.autograd.set_detect_anomaly(True)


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

def label_x_on_y(x, y):
    y_ = torch.zeros((x.shape[0], 10))
    y_[torch.arange(x.shape[0]), y] = 1
    return y_

def train(model, x, y_pos, y_neg):
    model.train(x, y_pos, y_neg)

def FF2_test(model, x, y):
    correct_rate = [model.predict(x).eq(y).float().mean().item()]
    return correct_rate

def FF2_main(num_epochs=1000, learning_rate=0.01):
    from FF2_seperate_model import Net

    optim = torch.optim.Adam

    model_FF2_sep = Net([784, 500, 500, 500], learning_rate=learning_rate, optimizer=optim)

    y_pos_tr = label_x_on_y(x_tr, y_tr)
    neg_label = get_negative_label(y_tr)
    y_neg_tr = label_x_on_y(x_tr, neg_label)

    train_correct_rate = []
    test_correct_rate = []

    for i in tqdm(range(num_epochs)):
        # 모델 훈련
        x_tr_gpu, y_pos_tr_gpu, y_neg_tr_gpu = x_tr.cuda(), y_pos_tr.cuda(), y_neg_tr.cuda()
        train(model=model_FF2_sep, x=x_tr_gpu, y_pos=y_pos_tr_gpu, y_neg=y_neg_tr_gpu)
        del x_tr_gpu, y_pos_tr_gpu, y_neg_tr_gpu
        torch.cuda.empty_cache()

        # 훈련 세트 검증
        x_tr_gpu = x_tr.cuda()
        correct_rate = FF2_test(model=model_FF2_sep, x=x_tr_gpu, y=y_tr.cuda())
        train_correct_rate.append(torch.tensor(correct_rate))
        del x_tr_gpu
        torch.cuda.empty_cache()

        # 테스트 세트 검증
        x_te_gpu = x_te.cuda()
        correct_rate = FF2_test(model=model_FF2_sep, x=x_te_gpu, y=y_te.cuda())
        test_correct_rate.append(torch.tensor(correct_rate))
        del x_te_gpu
        torch.cuda.empty_cache()

        # print(" train : ", train_correct_rate[-1].item(), end=" ")
        # print("test : ", test_correct_rate[-1].item())

    train_correct_rate = torch.cat(train_correct_rate)
    test_correct_rate = torch.cat(test_correct_rate)

    return train_correct_rate, test_correct_rate


if __name__ == "__main__":
    import MNIST_LOADER
    from GPUtil import showUtilization as gpu_usage
    import os

    # torch.manual_seed(1234)

    # 훈련 및 테스트 내역 저장할 디렉토리 생성
    history_dir = "FF2-seperate"
    try:
        os.mkdir(history_dir)
    except:
        print("The directory already exists")

    num_epochs = 1000
    train_loader, test_loader = MNIST_LOADER.MNIST_loaders(train_batch_size=50000, test_batch_size=10000)
    x_tr, y_tr = next(iter(train_loader))  # train data: x와 y 불러오기(train)
    x_te, y_te = next(iter(test_loader))  # test data : x와 y 불러오기(train)

    FF2_train_correct_rate, FF2_test_correct_rate = FF2_main(num_epochs=num_epochs, learning_rate=0.03)
    FF2_train_correct_rate, FF2_test_correct_rate = FF2_train_correct_rate.cpu().numpy(), FF2_test_correct_rate.cpu().numpy()
    np.save(history_dir + "/FF2_train_correct_rate.npy", FF2_train_correct_rate)
    np.save(history_dir + "/FF2_test_correct_rate.npy", FF2_test_correct_rate)

    x = range(1, num_epochs + 1)

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.plot(x, FF2_test_correct_rate)

    plt.title("TEST")
    plt.legend(["FF2-1"])
    plt.xlabel("epochs")
    plt.ylabel("test_correct_rate")

    plt.subplot(1, 2, 2)
    plt.plot(x, FF2_train_correct_rate)

    plt.title("TRAIN")
    plt.legend(["FF2-1"])
    plt.xlabel("epochs")
    plt.ylabel("train_correct_rate")

    plt.tight_layout()
    plt.show()

    print("Test  :", FF2_test_correct_rate[-1])
    print("Train :", FF2_train_correct_rate[-1])