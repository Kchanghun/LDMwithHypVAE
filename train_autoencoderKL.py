import os
import shutil
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from monai.utils import set_determinism

from inferers import LatentDiffusionInferer
from losses import PatchAdversarialLoss, PerceptualLoss
from nets import AutoencoderKL,PatchDiscriminator,DiffusionModelUNet

from schedulers import DDPMScheduler, PNDMScheduler, NoiseSchedules, Scheduler

from torch.utils import data
from torch.utils.data import Subset
from torchvision.transforms import ToTensor
import glob
import cv2

from torchvision import datasets
import torchvision.transforms as transforms
import argparse


def str_to_bool(value: str) -> bool:
    if isinstance(value, bool):
        return value
    val = value.lower()
    if val =='true' :
        return True
    elif val =="false":
        return False
    else:
        raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train AutoencoderKL with optional Euclidean/hyperbolic settings."
    )

    parser.add_argument(
        "--device_num",
        type=int,
        default=0,
        help="GPU device index to use (e.g., 0, 1).",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default='mnist',
        required=True,
        help="Dataset identifier or path to load.",
    )
    parser.add_argument(
        "--n_epochs",
        type=int,
        default=200,
        help="The number of training",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="train/validation batch size",
    )
    parser.add_argument(
        "--if_euclidean",
        type=str_to_bool,
        default=False,
        help="Use Euclidean geometry instead of hyperbolic (true/false).",
    )
    parser.add_argument(
        "--c",
        type=float,
        default=1.0,
        help="Curvature parameter c for hyperbolic vae geometry.",
    )
    parser.add_argument(
        "--ldim",
        type=int,
        default=3,
        help="Latent dimension of AutoEncoder.",
    )

    return parser.parse_args()

def main(args: argparse.Namespace) -> None:
    device_num = args.device_num
    dataset_name = args.dataset_name
    if_euclidean = args.if_euclidean
    c = args.c
    batch_size = args.batch_size
    
    
    device = torch.device(f"cuda:{device_num}")
    # ### Set deterministic training for reproducibility

    set_determinism(42)

    # ### Setup a data directory and download dataset
    # Specify a MONAI_DATA_DIRECTORY variable, where the data will be downloaded. If not specified a temporary directory will be used.

    # directory = os.environ.get("MONAI_DATA_DIRECTORY")
    directory = f"./data"
    root_dir = tempfile.mkdtemp() if directory is None else directory
    
    # ## Prepare training set data loader
    #
    # Here we will download the MEDNIST dataset and prepare the training set data loader. The MEDNIST dataset contains images of different body parts, including the hand, chest, and abdomen, in grayscale format. For this tutorial, we will use only the `Hand` class. We include data augmentation performed by the `RandAffine` transformation in the data transformations.
    class Dataset(data.Dataset):
        def __init__(self,data_dir='./data/CUB', split='train') -> None:
            super().__init__()

            self.split = split
            self.data_dir = data_dir
            # self.transform = ToTensor()
            self.transform = transforms.Compose([
                                    transforms.ToTensor(), # 이미지를 텐서로 변환
                                    # transforms.Normalize((0.5,), (0.5))
                                ])

            # self.vae_encoder = torch.load(f'logs/{path_vae_encoder}/model.pt', weights_only=False)
            
            self.data = []
            for img_idx, img_dir in enumerate(glob.glob(f'{self.data_dir}/{split}/*.png')):
                img_data = cv2.imread(img_dir)
                img_data = cv2.cvtColor(img_data, cv2.COLOR_BGR2RGB)

                self.data.append(img_data)

            self.features = None

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            x = self.data[idx]
            x = self.transform(x)
            # x = (x - 0.5) * 2
            return x
            
    def inverse_transform(x):
        if dataset_name=='CUB':
            return x
        else:
            return x/2+0.5

    
    transform = transforms.Compose([
        transforms.ToTensor(), # 이미지를 텐서로 변환
        transforms.Pad(padding=2 if 'mnist' in dataset_name else 0, fill=0, padding_mode="constant"),
        transforms.Normalize((0.5,), (0.5)) # (평균, 표준편차)로 정규화
    ])

    if dataset_name=='CUB':
        train_ds = Dataset(data_dir=f'{root_dir}/CUB',split='train')
        val_ds = Dataset(data_dir=f'{root_dir}/CUB',split='valid')
        train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)
    else:
        if dataset_name=='mednist':
            from monai.data import DataLoader, Dataset
            from monai import transforms as monai_transforms
            train_data = MedNISTDataset(root_dir=root_dir, section="training", download=False, seed=0)
            train_datalist = [{"image": item["image"]} for item in train_data.data if item["class_name"] == "Hand"]
            image_size = 64
            train_transforms = monai_transforms.Compose(
                [
                    monai_transforms.LoadImaged(keys=["image"]),
                    monai_transforms.EnsureChannelFirstd(keys=["image"]),
                    monai_transforms.ScaleIntensityRanged(keys=["image"], a_min=0.0, a_max=255.0, b_min=0.0, b_max=1.0, clip=True),
                    monai_transforms.RandAffined(
                        keys=["image"],
                        rotate_range=[(-np.pi / 36, np.pi / 36), (-np.pi / 36, np.pi / 36)],
                        translate_range=[(-1, 1), (-1, 1)],
                        scale_range=[(-0.05, 0.05), (-0.05, 0.05)],
                        spatial_size=[image_size, image_size],
                        padding_mode="zeros",
                        prob=0.5,
                    ),
                ]
            )
            train_ds = Dataset(data=train_datalist, transform=train_transforms)
            train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, persistent_workers=True)
            
            val_data = MedNISTDataset(root_dir=root_dir, section="validation", download=False, seed=0)
            val_datalist = [{"image": item["image"]} for item in val_data.data if item["class_name"] == "Hand"]
            val_transforms = monai_transforms.Compose(
                [
                    monai_transforms.LoadImaged(keys=["image"]),
                    monai_transforms.EnsureChannelFirstd(keys=["image"]),
                    monai_transforms.ScaleIntensityRanged(keys=["image"], a_min=0.0, a_max=255.0, b_min=0.0, b_max=1.0, clip=True),
                ]
            )
            val_ds = Dataset(data=val_datalist, transform=val_transforms)
            val_loader = DataLoader(val_ds, batch_size=64, shuffle=True, num_workers=4, persistent_workers=True)
        else:
            
            if dataset_name=='mnist':
                full_train_dataset = datasets.MNIST(root=f"{root_dir}/mnist", train=True, transform=transform, download=True)
                test_data = datasets.MNIST(root=f"{root_dir}/mnist", train=False, transform=transform, download=True)
            elif dataset_name=='fasion_mnist':
                full_train_dataset = datasets.FashionMNIST(root=f"{root_dir}/fashion_mnist", train=True, transform=transform, download=True)
                test_data = datasets.FashionMNIST(root=f"{root_dir}/fasion_mnist", train=False, transform=transform, download=True)
            elif dataset_name=='cifar':
                full_train_dataset = datasets.CIFAR10(root=f"{root_dir}/cifar", train=True, transform=transform, download=True)
                test_data = datasets.CIFAR10(root=f"{root_dir}/cifar", train=False, transform=transform, download=True)
                

            num_train = len(full_train_dataset)
            indices = torch.randperm(num_train, generator=torch.Generator().manual_seed(42)).tolist()
            split = int(0.9 * num_train)

            train_subset = Subset(full_train_dataset, indices[:split])
            val_subset = Subset(full_train_dataset, indices[split:])

            train_loader = torch.utils.data.DataLoader(train_subset, batch_size=batch_size, shuffle=True)
            val_loader =  torch.utils.data.DataLoader(val_subset, batch_size=batch_size, shuffle=True)

        

    autoencoderkl = AutoencoderKL(
        spatial_dims=2,
        in_channels=1 if 'nist' in dataset_name else 3,
        out_channels=1 if 'nist' in dataset_name else 3,
        num_channels=(128, 128, 256),
        latent_channels=args.ldim,
        num_res_blocks=2,
        attention_levels=(False, False, False),
        with_encoder_nonlocal_attn=False,
        with_decoder_nonlocal_attn=False,
        if_euclidean=if_euclidean,
        c=c,
        dataset_name=dataset_name,
    )

    if autoencoderkl.if_euclidean:
        print(f'ldm_EucNormal_{dataset_name}_autoencoderKL.pt')
    else:
        print(f'ldm_PGMNormal{abs(autoencoderkl.c)}_{dataset_name}_autoencoderKL.pt')
        

    autoencoderkl = autoencoderkl.to(device)


    perceptual_loss = PerceptualLoss(spatial_dims=2, network_type="resnet50")
    perceptual_loss.to(device)
    perceptual_weight = 0.001

    # 
    discriminator = PatchDiscriminator(spatial_dims=2, num_layers_d=3, num_channels=64, in_channels=1 if 'nist' in dataset_name else 3, out_channels=1 if 'nist' in dataset_name else 3)
    discriminator = discriminator.to(device)

    adv_loss = PatchAdversarialLoss(criterion="least_squares")
    adv_weight = 0.01

    # 
    optimizer_g = torch.optim.Adam(autoencoderkl.parameters(), lr=1e-4)
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=5e-4)

    # For mixed precision training
    scaler_g = torch.cuda.amp.GradScaler()
    scaler_d = torch.cuda.amp.GradScaler()



    # 
    kl_weight = 1e-5
    val_interval = 100
    autoencoder_warm_up_n_epochs = 10

    epoch_recon_losses = []
    epoch_gen_losses = []
    epoch_disc_losses = []
    val_recon_losses = []
    intermediary_images = []
    num_example_images = 4

    print(device)
    for epoch in range(args.n_epochs):
        autoencoderkl.train()
        discriminator.train()
        epoch_loss = 0
        gen_epoch_loss = 0
        disc_epoch_loss = 0
        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), ncols=110)
        progress_bar.set_description(f"Epoch {epoch}")
        for step, batch in progress_bar:
            if dataset_name=='mednist':
                images = batch["image"].to(device)
            elif dataset_name=='CUB':
                images = batch.to(device)
            else:
                images = batch[0].to(device)
            optimizer_g.zero_grad(set_to_none=True)

            with autocast(enabled=True):
                reconstruction, z_mu, z_sigma, kl_loss = autoencoderkl(images)

                recons_loss = F.l1_loss(reconstruction.float(), images.float())
                p_loss = perceptual_loss(reconstruction.float(), images.float())
                if autoencoderkl.if_euclidean:
                    
                    kl_loss = 0.5 * torch.sum(z_mu.pow(2) + z_sigma.pow(2) - torch.log(z_sigma.pow(2)) - 1, dim=[1, 2, 3])
                    kl_loss = torch.sum(kl_loss) / kl_loss.shape[0]
                
                loss_g = recons_loss + (kl_weight * kl_loss) + (perceptual_weight * p_loss)

                if epoch > autoencoder_warm_up_n_epochs:
                    logits_fake = discriminator(reconstruction.contiguous().float())[-1]
                    generator_loss = adv_loss(logits_fake, target_is_real=True, for_discriminator=False)
                    loss_g += adv_weight * generator_loss

            scaler_g.scale(loss_g).backward()
            scaler_g.step(optimizer_g)
            scaler_g.update()

            if epoch > autoencoder_warm_up_n_epochs:
                with autocast(enabled=True):
                    optimizer_d.zero_grad(set_to_none=True)

                    logits_fake = discriminator(reconstruction.contiguous().detach())[-1]
                    loss_d_fake = adv_loss(logits_fake, target_is_real=False, for_discriminator=True)
                    logits_real = discriminator(images.contiguous().detach())[-1]
                    loss_d_real = adv_loss(logits_real, target_is_real=True, for_discriminator=True)
                    discriminator_loss = (loss_d_fake + loss_d_real) * 0.5

                    loss_d = adv_weight * discriminator_loss

                scaler_d.scale(loss_d).backward()
                scaler_d.step(optimizer_d)
                scaler_d.update()

            epoch_loss += recons_loss.item()
            if epoch > autoencoder_warm_up_n_epochs:
                gen_epoch_loss += generator_loss.item()
                disc_epoch_loss += discriminator_loss.item()

            progress_bar.set_postfix(
                {
                    "recons_loss": epoch_loss / (step + 1),
                    "gen_loss": gen_epoch_loss / (step + 1),
                    "disc_loss": disc_epoch_loss / (step + 1),
                }
            )
        epoch_recon_losses.append(epoch_loss / (step + 1))
        epoch_gen_losses.append(gen_epoch_loss / (step + 1))
        epoch_disc_losses.append(disc_epoch_loss / (step + 1))

        if (epoch + 1) % val_interval == 0:
            autoencoderkl.eval()
            val_loss = 0
            with torch.no_grad():
                for val_step, batch in enumerate(val_loader, start=1):
                    if dataset_name=='mednist':
                        images = batch["image"].to(device)
                    elif dataset_name=='CUB':
                        images = batch.to(device)
                    else:
                        images = batch[0].to(device)

                    with autocast(enabled=True):
                        reconstruction, z_mu, z_sigma, _ = autoencoderkl(images)
                        
                        ncols = 5
                        for image_n in range(ncols):
                            plt.subplot(1,ncols,image_n+1)
                            plt.imshow(inverse_transform(reconstruction[image_n].permute(1,2,0).clone().detach().cpu().float()).clip(0,1))
                            plt.axis("off")
                        if autoencoderkl.if_euclidean:
                            plt.savefig(f'temp_euc_{dataset_name}_kl{kl_weight}_{epoch+1}.png')
                        else:
                            plt.savefig(f'temp_pgm{abs(autoencoderkl.c)}_kl{kl_weight}_{dataset_name}_{epoch+1}.png')
                            
                        plt.close()
                        
                        # Get the first reconstruction from the first validation batch for visualisation purposes
                        if val_step == 1:
                            intermediary_images.append(reconstruction[:num_example_images, 0])

                        recons_loss = F.l1_loss(images.float(), reconstruction.float())

                    val_loss += recons_loss.item()

            val_loss /= val_step
            val_recon_losses.append(val_loss)
            print(f"epoch {epoch + 1} val loss: {val_loss:.4f}")
            # if autoencoderkl.if_euclidean:
            #     torch.save(autoencoderkl, f'ckpt/ldm_EucNormal_{dataset_name}_kl{kl_weight}_autoencoderKL_{epoch}.pt')
            # else:
            #     torch.save(autoencoderkl, f'ckpt/ldm_PGMNormal{abs(autoencoderkl.c)}_{dataset_name}_kl{kl_weight}_ldim8_autoencoderKL_{epoch}.pt')

    progress_bar.close()

    if autoencoderkl.if_euclidean:
        torch.save(autoencoderkl, f'ckpt/ldm_EucNormal_{dataset_name}_ldim{args.ldim}_autoencoderKL.pt')
    else:
        torch.save(autoencoderkl, f'ckpt/ldm_PGMNormal{abs(autoencoderkl.c)}_{dataset_name}_ldim{args.ldim}_autoencoderKL.pt')

    del discriminator
    del perceptual_loss
    torch.cuda.empty_cache()


    if directory is None:
        shutil.rmtree(root_dir)


if __name__ == "__main__":
    args = parse_args()
    main(args)