import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import argparse
import network
import torch.utils.tensorboard

from collections import defaultdict
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import MNIST
from tqdm import tqdm
from torch.utils.tensorboard.writer import SummaryWriter
from util import set_seed, accuracy

class Opts: #layer 노드 개수 : 2000, 배치 사이즈 200, 학습률 0.0001, 가중치감소 0, 임계값 10, 60에포크마다 결과 출력, gpu사용
    hard_negatives = True
    layer_size = 2000

    batch_size = 200
    lr = 0.0001
    weight_decay = 0
    epochs = 60
    steps_per_block = 60
    theta = 10.
    
    seed = 0
    device = 'cuda'


def norm_y(y_one_hot: torch.Tensor):    #정답라벨 정규화?
    return y_one_hot.sub(0.1307).div(0.3081)

@torch.no_grad()    #데코레이트 @를 사용하면 아래 메소드에 적용됨, torch.no_grad()는 gradient계산이 비활성화되어 가중치 업데이트를 진행하지 않음 => 학습이 아닌 추론할때 사용하여 연산 속도 향상
def test(network_ff, linear_cf, test_loader, opts): #추론(test) 메소드
    all_outputs = []
    all_labels = []
    all_logits = []

    for (x_test, y_test) in test_loader:    #test data가져오기 X:MNIST이미지, Y:정답라벨
        x_test, y_test = x_test.to(opts.device), y_test.to(opts.device) #데이터 GPU로 보내기
        x_test = x_test.view(x_test.shape[0], -1)   #flatten이랑 비슷한듯?

        acts_for_labels = []

        # slow method
        for label in range(10):
            test_label = torch.ones_like(y_test).fill_(label)   #정답 라벨과 동일한 크기와 요소 label로 이루어진 텐서 생성
            test_label = norm_y(F.one_hot(test_label, num_classes=10))  #텐서 정규화
            x_with_labels = torch.cat((x_test, test_label), dim=1)  #텐서의 dim=1 (여기선 행)에서 이미지 데이터와 정답 라벨 연결 - 가로로
            
            acts = network_ff(x_with_labels)
            acts = acts.norm(dim=-1)
            acts_for_labels.append(acts)
        
        # these are logits
        acts_for_labels = torch.stack(acts_for_labels, dim=1) #should be BSZxLABELSxLAYERS (10)
        all_outputs.append(acts_for_labels)
        all_labels.append(y_test)

        # quick method
        neutral_label = norm_y(torch.full((x_test.shape[0], 10), 0.1, device=opts.device)) #중립라벨 만들기
        acts = network_ff(torch.cat((x_test, neutral_label), dim=1))    #중립 라벨과 테스트 이미지 가로로 결합
        logits = linear_cf(acts.view(acts.shape[0], -1))    #연산
        all_logits.append(logits)   #연산 결과 저장

    all_outputs = torch.cat(all_outputs)
    all_labels = torch.cat(all_labels)
    all_logits = torch.cat(all_logits)

    slow_acc = accuracy(all_outputs.mean(dim=-1), all_labels, topk=(1,))[0]
    fast_acc = accuracy(all_logits, all_labels, topk=(1,))[0]
    return slow_acc, fast_acc

def train(network_ff, optimizer, linear_cf, optimizer_cf, train_loader, start_block, opts):
    running_loss = 0.
    running_ce = 0.

    for (x, y_pos) in train_loader: #MNIST 이미지 데이터 + 정답 라벨(=positive)
        x, y_pos = x.to(opts.device), y_pos.to(opts.device) #데이터 gpu로 옮김
        x = x.view(opts.batch_size, -1) #훈련 데이터 6만장이고 배치 사이즈가 200이므로 텐서 형태는 [200, 300]이 되겠죵?

        # positive pairs
        y_pos_one_hot = norm_y(F.one_hot(y_pos, num_classes=10))    #정답 라벨 텐서화(클래스 10개) 및 정규화 
        x_pos = torch.cat((x, y_pos_one_hot), dim=1)    #입력 데이터의 끝에 라벨 붙이기
        
        # sample negatives (and train linear cf)
        with torch.no_grad():   #은닉층은 가중치 업데이트 x
            ys = network_ff(torch.cat((x, torch.ones_like(y_pos_one_hot).fill_(0.1)), dim=1))   #중립 라벨 붙이고 네트워크 입력 후 모든 블럭의 각 layer출력 값 할당

        with torch.enable_grad():   #출력층 입력 및 출력값을 이용해 cross entropy를 통한 업데이트
            logits = linear_cf(ys.view(ys.shape[0], -1).detach())   #모든 층의 출력값(8000개의 행)을 입력으로 받은 layer의 10개 클래스 출력
            ce = F.cross_entropy(logits, y_pos) #위 출력값과 정답라벨을 통한 손실함수
            ce.backward()   #마지막 층 gradient 구하기
            running_ce += ce.detach()   #CE손실함수 값 저장

        optimizer_cf.step() #Adam을 사용한 마지막 블럭 가중치 업데이트
        optimizer_cf.zero_grad()    #다음 업데이트를 위해 gradient 0으로 초기화

        # negative pairs from softmax layer - 소프트 맥스 값 중 가장 큰 값의 인덱스를 제외한 인덱스를 이용하여 입력 데이터 x에 
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        idx = torch.where(preds != y_pos)
        y_hard_one_hot = norm_y(F.one_hot(preds, num_classes=10))
        x_hard = torch.cat((x, y_hard_one_hot), dim=1)[idx] #예측값이 틀린 데이터(예측 라벨 + 입력 이미지 = 794)만 가져옴

        # negative pairs from random labels
        y_rand = torch.randint(0, 10, (opts.batch_size,), device=opts.device)
        idx = torch.where(y_rand != y_pos) # correct labels
        y_rand_one_hot = norm_y(F.one_hot(y_rand, num_classes=10))
        x_rand = torch.cat((x, y_rand_one_hot), dim=1) #[idx] # keeping positives seems to work better  - negative data에서 몇개의 이미지에 대한 알맞은 라벨의 존재는 성능을 향상시킨다

        x_neg = x_rand  #랜덤 라벨을 negative data에 사용하는 것이 기본 값
        if opts.hard_negatives: #hard_negatives flag = True이면 랜덤 라벨이 아닌 하드 라벨 사용 - 해당 코드에서는 hard negative 사용
            x_neg = torch.cat((x_neg, x_hard), dim=0)   #rand negative와 hard negative 수직으로 연결 - 왜?   
            
        with torch.enable_grad():
            z_pos = network_ff(x_pos, cat=False)    #pos data를 입력으로 받은 네트워크의 블록별 활성화 값
            z_neg = network_ff(x_neg, cat=False)    #negative data를 입력으로 받은 네트워크의 블록별 활성화 값

            for idx, (zp, zn) in enumerate(zip(z_pos, z_neg)):  #모든 블럭의 각각 가중ㅊ
                if idx < start_block:   #start블럭 보다 이전의 블럭의 연산결과 무시
                    continue

                positive_loss = torch.log(1 + torch.exp((-zp.norm(dim=-1) + opts.theta))).mean()    #pos 손실함수
                negative_loss = torch.log(1 + torch.exp((zn.norm(dim=-1) - opts.theta))).mean()     #neg 손실함수
                loss = positive_loss + negative_loss    #손실함수
                loss.backward() #해당 블럭 gradient 계산

                running_loss += loss.detach()   #손실함수 값 저장
                optimizer[idx].step()   #각 블럭의 가중치 업데이트
                optimizer[idx].zero_grad()
    
    running_loss /= len(train_loader)   #모든 층 가중치 업데이트한 손실 함수값 평균
    running_ce /= len(train_loader)     #마지막 층 가중치 업데이트한 손실 함수값 평균

    return running_loss, running_ce

def main(opts):
    #set_seed(opts.seed)

    T_train = transforms.Compose([  #훈련 데이터 텐서화 및 정규화에 
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    T_test = transforms.Compose([   #시험 데이터 텐서화 및 정규화에 사용
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_loader = DataLoader(MNIST("~/data", train=True, download=True, transform=T_train), 
                              batch_size=opts.batch_size, shuffle=True, drop_last=True, num_workers=4,
                              persistent_workers=True)  #훈련 데이터 로드
    
    test_loader = DataLoader(MNIST("~/data", train=False, download=True, transform=T_test), 
                             batch_size=opts.batch_size, shuffle=True, num_workers=4,
                             persistent_workers=True)   #시험 데이터 로드

    size = opts.layer_size  #각 층 노드 수 2000개
    network_ff = network.Network(dims=[28*28 + 10, size, size, size, size]).to(opts.device) #이미지 데이터에 정답 라벨 추가한 784+10 = 794개의 입력 차원 => [794, 2000, 2000, 2000, 2000] - 총 4개의 layer
    print(network_ff)   #네트워크 정보 출력
    #이게 slow method겠지?

    # Create one optimizer for evrey relu layer (block) - 모든 relu층에 대한 최적화 함수 생성
    optimizers = [
        torch.optim.Adam(block.parameters(), lr=opts.lr, weight_decay=opts.weight_decay)
            for block in network_ff.blocks.children()   #각 relu층에 대해 독립적인 옵티마이저 사용가능 - Adam
    ] 

    # Softmax layer for predicting classes from embeddings (fast method) - 임베딩(fast method)으로부터의 예측한 클래스들을 위한 소프트맥스 층
    linear_cf = nn.Linear(size*network_ff.n_blocks, 10).to(opts.device) #입력 차원 : 2000 * 4(블럭 수) = 8000, 출력 차원 : 10, 선형변환 레이어 생성
    optimizer_cf = torch.optim.Adam(linear_cf.parameters(), lr=0.0001)  #위에서 정의한 선형 변환 레이어의 파라미터 가져와서 Adam으로 최적화 하는 함수 생성
    #fast method는 층 하나에 입력 다 받고 10개 클래스 출력? - 그래서 빠른가봉가
    writer = SummaryWriter()

    start_block = 0
    for step in range(1, opts.epochs+1):    #1스텝 당 1에포크, 1스텝부터 60스텝까지
        running_loss, running_ce = train(network_ff, optimizers, linear_cf, optimizer_cf,
                                         train_loader, start_block, opts)   
        if step % opts.steps_per_block == 0:    #마지막 step일때
            if start_block+1 < network_ff.n_blocks: #start_block + 1 < 4 => start_block <3일때
                start_block += 1    #start_block 카운트 + 1
                print("Freezing block", start_block-1)  #출력

        writer.add_scalar("train/loss", running_loss, step)
        writer.add_scalar("train/ce", running_ce, step)

        train_slow_acc, train_fast_acc = test(network_ff, linear_cf, train_loader, opts)
        test_slow_acc, test_fast_acc = test(network_ff, linear_cf, test_loader, opts)

        writer.add_scalar("acc_fast/train", train_fast_acc, step)
        writer.add_scalar("acc_fast/test", test_fast_acc, step)
        writer.add_scalar("acc_slow/train", train_slow_acc, step)
        writer.add_scalar("acc_slow/test", test_slow_acc, step)

        print(f"Step {step:03d} Loss: {running_loss:.4f} CE: {running_ce:.4f}",
              f"-- TRAIN: fast {train_fast_acc:.2f} (err {(100. - train_fast_acc):.2f}) slow {train_slow_acc:.2f} (err {(100. - train_slow_acc):.2f})",
              f"-- TEST: fast {test_fast_acc:.2f} (err {(100. - test_fast_acc):.2f}) - slow {test_slow_acc:.2f} (err {(100. - test_slow_acc):.2f})")

if __name__ == '__main__':
    opts = Opts()
    main(opts)