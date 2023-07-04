import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as utils
import torchvision.datasets as dsets
import torchvision.transforms as transforms
import numpy as np
from matplotlib import pyplot as plt

standardizator = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize(mean=(0.5,), std=(0.5,)),
        transforms.Lambda(lambda x: torch.flatten(x))])  # 3 for RGB channels이나 실제론 gray scale

def train(dataloader, progress):
    generator.train()
    discriminator.train()
    train_loss_discriminator = 0
    train_loss_generator = 0
    for batch_idx, (real_images, _) in enumerate(dataloader):

        real_images = real_images.to(device)
        batch_size = real_images.shape[0]

        # 진짜 이미지와 가짜 이미지에 대한 레이블 생성
        real_labels = torch.ones(batch_size, 1).to(device)
        fake_labels = torch.zeros(batch_size, 1).to(device)

        # 생성기 입력으로 사용할 잡음 생성
        z = torch.randn(batch_size, z_dim).to(device)

        # 생성기로 가짜 이미지 생성
        fake_images = generator(z)

        # 판별기 학습
        real_outputs = discriminator(real_images)
        fake_outputs = discriminator(fake_images)
        d_loss_real = bceloss(real_outputs, real_labels)
        d_loss_fake = bceloss(fake_outputs, fake_labels)
        d_loss = d_loss_real + d_loss_fake
        train_loss_discriminator+=d_loss.item()

        dis_optimizer.zero_grad()
        d_loss.backward()
        dis_optimizer.step()

        # 생성기 학습
        if progress%2==0:
            fake_images = generator(z)
            fake_outputs = discriminator(fake_images)
            g_loss = bceloss(fake_outputs, real_labels)
            train_loss_generator+=g_loss.item()

            gen_optimizer.zero_grad()
            g_loss.backward()
            gen_optimizer.step()

    print(f"Epoch [{progress}/{num_epochs}], d_loss: {train_loss_discriminator:.4f}, g_loss: {train_loss_generator:.4f}")

def test(dataloader, progress):
    generator.eval()
    discriminator.eval()
    z = torch.randn(50, z_dim).to(device)
    generated_images = generator(z)
    generated_images = generated_images.view(-1, 28, 28).detach().cpu()
    savedir = output_dir+'/images/'+str(progress)
    os.makedirs(savedir, exist_ok=True)
    for i, image in enumerate(generated_images):
        filename = f"epoch_{progress}_image_{i+1}.jpg"  # 이미지 파일명 설정
        filepath = os.path.join(savedir, filename)
        plt.imsave(filepath, image, cmap='gray')
    print(f"{progress} epoch : the generated images saved")

    # real과 fake에 대한 손실함수 계산
    real_loss = 0.0
    fake_loss = 0.0
    for batch_idx, (real_images, _) in enumerate(dataloader):
        real_images = real_images.to(device)
        batch_size = real_images.shape[0]

        real_labels = torch.ones(batch_size, 1).to(device)
        fake_labels = torch.zeros(batch_size, 1).to(device)

        real_outputs = discriminator(real_images)
        fake_images = generator(torch.randn(batch_size, z_dim).to(device))
        fake_outputs = discriminator(fake_images)

        real_loss += bceloss(real_outputs, real_labels).item()
        fake_loss += bceloss(fake_outputs, fake_labels).item()
    loss = real_loss + fake_loss
    print(f"real loss : {real_loss}, fake loss : {fake_loss}, total loss : {loss}")
    return real_loss, fake_loss, loss

def main(num_epochs = 300, dis_name_pattern='dis_epoch_{}.pt', gen_name_pattern='gen_epoch_{}.pt'):
    from tqdm import tqdm
    test_real_loss = []
    test_fake_loss = []
    test_loss = []
    for i in tqdm(range(num_epochs)):
        train(dataloader=train_data_loader, progress = i+1)
        real_loss, fake_loss, loss = test(dataloader=test_data_loader, progress = i+1)
        test_real_loss.append(torch.tensor(real_loss))
        test_fake_loss.append(torch.tensor(fake_loss))
        test_loss.append(torch.tensor(loss))
        dis_path = os.path.join(model_save_path, dis_name_pattern.format(i+1))
        gen_path = os.path.join(model_save_path, gen_name_pattern.format(i+1))
        torch.save(discriminator.state_dict(), dis_path)
        torch.save(generator.state_dict(), gen_path)
    test_real_loss = torch.cat(test_real_loss,dim=0).cpu().numpy()
    test_fake_loss = torch.cat(test_fake_loss,dim=0).cpu().numpy()
    test_loss = torch.cat(test_loss,dim=0).cpu().numpy()
    history_dir = output_dir+'/loss'
    os.makedirs(history_dir, exist_ok=True)
    np.save(history_dir + "/test_real_loss.npy", test_real_loss)
    np.save(history_dir + "/test_fake_loss.npy", test_fake_loss)
    np.save(history_dir + "/test_loss.npy", test_loss)

if __name__ == "__main__":

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"using {device} device")

    import gan1_model
    z_dim = 100
    learning_rate = 0.0002
    num_epochs = 300
    generator = gan1_model.Generator(input_dim=z_dim, output_dim=784).to(device)
    discriminator = gan1_model.Discriminator(input_dim=784).to(device)
    gen_optimizer = optim.Adam(generator.parameters(), lr=learning_rate)
    dis_optimizer = optim.Adam(discriminator.parameters(), lr=learning_rate)
    bceloss = nn.BCEWithLogitsLoss()

    train_batch_size = 64
    test_batch_size = 128
    train_data = dsets.MNIST(root='data/', train=True, transform=standardizator, download=True)
    test_data  = dsets.MNIST(root='data/', train=False, transform=standardizator, download=True)
    train_data_loader = torch.utils.data.DataLoader(train_data, train_batch_size, shuffle=True)
    test_data_loader  = torch.utils.data.DataLoader(test_data, test_batch_size, shuffle=False)
    print(train_data[0])
    import os
    output_dir = 'BP-GAN'
    model_save_path = 'BP-GAN/epochs'
    os.makedirs(model_save_path, exist_ok=True)
    try:
        os.mkdir(output_dir)
    except:
        print("the dir already exists")
    main()