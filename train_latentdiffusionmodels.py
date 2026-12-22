# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.14.4
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# +
# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# -

# # 2D Latent Diffusion Model
#
# In this tutorial, we will walk through the process of using the MONAI Generative Models package to generate synthetic data using Latent Diffusion Models (LDM)  [1, 2]. Specifically, we will focus on training an LDM to create synthetic X-ray images of hands from the MEDNIST dataset.
#
# [1] - Rombach et al. "High-Resolution Image Synthesis with Latent Diffusion Models" https://arxiv.org/abs/2112.10752
#
# [2] - Pinaya et al. "Brain imaging generation with latent diffusion models" https://arxiv.org/abs/2209.07162
#

# ### Set up environment

# !python -c "import monai" || pip install -q "monai-weekly[tqdm]"
# !python -c "import matplotlib" || pip install -q matplotlib
# %matplotlib inline

# ### Setup imports

# +
import os
import shutil
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
# from monai import transforms
from monai.apps import MedNISTDataset
from monai.config import print_config
from monai.data import DataLoader, Dataset
from monai.utils import first, set_determinism
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm


from inferers import LatentDiffusionInferer
from nets import AutoencoderKL, DiffusionModelUNet
from schedulers import DDPMScheduler, DDIMScheduler, PNDMScheduler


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
    print(root_dir)

    # ## Prepare training set data loader
    #
    # Here we will download the MEDNIST dataset and prepare the training set data loader. The MEDNIST dataset contains images of different body parts, including the hand, chest, and abdomen, in grayscale format. For this tutorial, we will use only the `Hand` class. We include data augmentation performed by the `RandAffine` transformation in the data transformations.
    class Dataset(data.Dataset):
        def __init__(self,data_dir='./data/CUB', split='train') -> None:
            super().__init__()

            self.split = split
            self.data_dir = data_dir
            self.transform = transforms.Compose([
                                    transforms.ToTensor(), # 이미지를 텐서로 변환
                                    # transforms.Normalize((0.5,), (0.5)) # (평균, 표준편차)로 정규화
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
        # return x/2+0.5
        return x

    batch_size = 256

    transform = transforms.Compose([
        transforms.ToTensor(), # 이미지를 텐서로 변환
        transforms.Normalize((0.5,), (0.5)) # (평균, 표준편차)로 정규화
    ])


    if dataset_name=='CUB':
        train_ds = Dataset(data_dir=f'{root_dir}/CUB',split='train')
        val_ds = Dataset(data_dir=f'{root_dir}/CUB',split='valid')
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)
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


    
    if args.if_euclidean==False:
        model_name = f"ldm_PGMNormal{abs(c)}_{dataset_name}"
    else:
        model_name = f"ldm_EucNormal_{dataset_name}"
    # model_name = f"ldm_{encoder_geometry}Normal1.0_cifar_kl0.0001"

    # autoencoderkl = torch.load(f'{model_name}_ldim8_autoencoderKL_{epoch}.pt',weights_only=False)
    # autoencoderkl = torch.load(f'{model_name}_ldim8_done_autoencoderKL.pt',weights_only=False)
    # autoencoderkl = torch.load(f'{model_name}_ldim4_autoencoderKL.pt',weights_only=False)
    autoencoderkl = torch.load(f'./ckpt/{model_name}_ldim{args.ldim}_autoencoderKL.pt',weights_only=False)
    

    # autoencoderkl = torch.load(f'ldm_{encoder_geometry}Normal_cifar_autoencoderKL_499.pt',weights_only=False)

    autoencoderkl = autoencoderkl.to(device)
    # +
    unet = DiffusionModelUNet(
        spatial_dims=2,
        in_channels=args.ldim*2 if args.if_euclidean else args.ldim*3,
        out_channels=args.ldim*2 if args.if_euclidean else args.ldim*3,
        num_res_blocks=2,
        
        # batch 64
        # num_channels=(128, 256,256, 256, 512),
        # attention_levels=(True, True, True, True, True),
        # attention_levels=(False, True, True, True, True),
        # num_head_channels=(128,256, 256, 256, 512),
        
        # num_channels=(320, 640, 1280, 1280),
        # attention_levels=(True, True,True, True),
        # attention_levels=(False, True,True, True),
        # num_head_channels=(64,64,64,64),
        
        num_channels=(128,256,512) if 'mnist' in dataset_name else (256,512,512,1024),
        attention_levels=(False,True,True) if 'mnist' in dataset_name else (False,True,True,True),
        num_head_channels=(0,256,512) if 'mnist' in dataset_name else (0,64,64,64),
        
        # num_channels=(256,512,512,1024),
        # attention_levels=(False,True,True,True),
        # num_head_channels=(0,64,64,64),
        
    )

    # 0.2
    scheduler = DDPMScheduler(num_train_timesteps=1000, schedule="linear_beta", beta_start=0.0001, beta_end=0.02 )

    # 0.2
    # scheduler = DDPMScheduler(num_train_timesteps=1000, schedule="linear_beta", beta_start=0.00085, beta_end=0.012 )
    # -


    with torch.no_grad():
        for idx, check_data in enumerate(train_loader):
            with autocast(enabled=True):
                if dataset_name=='mednist':
                    z = autoencoderkl.encode_stage_2_inputs(check_data["image"].to(device))
                elif dataset_name=='CUB':
                    # reparam
                    # z = autoencoderkl.encode_stage_2_inputs(check_data.to(device))
                    
                    # Euc
                    # z, _ = autoencoderkl.encode(check_data.to(device))
                    
                    # pgm latent
                    z_mu, z_sigma = autoencoderkl.encode(check_data.to(device))
                    z = torch.concat([z_mu,torch.log(z_sigma)*2],dim=1)
                    # z = torch.concat([z_mu,z_sigma],dim=1)
                else:
                    # z = autoencoderkl.encode_stage_2_inputs(check_data[0].to(device))
                    
                    z_mu, z_sigma = autoencoderkl.encode(check_data[0].to(device))
                    z = torch.concat([z_mu,torch.log(z_sigma)*2],dim=1)
                
                if idx==0:
                    temp_z = z
                else:
                    temp_z = torch.concat([temp_z,z])
                

    print(f"Scaling factor set to {1/torch.std(temp_z)}")
    print(f"Mean of Z {temp_z.mean()}")
    scale_factor = (1 / torch.std(temp_z.flatten(1),dim=1)).mean()
    print(scale_factor)
    # scale_factor = 0.1
    # # -

    # # We define the inferer using the scale factor:

    inferer = LatentDiffusionInferer(scheduler, scale_factor=scale_factor,geometry_type="Euc" if if_euclidean else "PGM")

    # # ### Train diffusion model
    # #
    # # It takes about ~80 min to train the model.

    # # +
    optimizer = torch.optim.AdamW(unet.parameters(), lr=2e-4)

    unet = unet.to(device)
    val_interval = 1
    epoch_losses = []
    val_losses = []
    scaler = GradScaler()
    best_val = 100
    for epoch in range(args.n_epochs):
        unet.train()
        autoencoderkl.eval()
        epoch_loss = 0
        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), ncols=70)
        progress_bar.set_description(f"Epoch {epoch}")
        for step, batch in progress_bar:
            optimizer.zero_grad(set_to_none=True)
            if dataset_name=='CUB':
                images = batch.to(device)
            else:
                images = batch[0].to(device)
                # class_labels = batch[1].to(device)
                # with autocast(enabled=True):
                #     z_mu, z_sigma = autoencoderkl.encode(images)
                #     # z, _ = autoencoderkl.sampling(z_mu, z_sigma)
                #     z = torch.concat([z_mu,z_sigma.log()*2],dim=1)
                #     noise = torch.randn_like(z).to(device)
                #     timesteps = torch.randint(0, inferer.scheduler.num_train_timesteps, (z.shape[0],), device=z.device).long()
                #     noise_pred = inferer(
                #         inputs=images, diffusion_model=unet, noise=noise, timesteps=timesteps, autoencoder_model=autoencoderkl,
                #         # class_labels=class_labels
                #     )
                
            with autocast(enabled=True):
                # reparam
                # z_mu, z_sigma = autoencoderkl.encode(images)
                # z, _ = autoencoderkl.sampling(z_mu, z_sigma)
                
                # only mu
                # z, _ = autoencoderkl.encode(images)
                
                # PGM
                z_mu, z_sigma = autoencoderkl.encode(images)
                z = torch.concat([z_mu,z_sigma.log()*2],dim=1)
                
                noise = torch.randn_like(z).to(device)
                timesteps = torch.randint(0, inferer.scheduler.num_train_timesteps, (z.shape[0],), device=z.device).long()
                noise_pred = inferer(
                    inputs=images, diffusion_model=unet, noise=noise, timesteps=timesteps, autoencoder_model=autoencoderkl,
                    # class_labels=class_labels
                )
            
            loss = F.mse_loss(noise_pred.float(), noise.float())

            scaler.scale(loss).backward()
            
            torch.nn.utils.clip_grad_norm_ (unet.parameters (), 10.0)
            
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()

            progress_bar.set_postfix({"loss": epoch_loss / (step + 1)})
        
        # if epoch%10==0:
        #     torch.save(unet, f'temp_{model_name}_DDPM.pt')
            
            
        epoch_losses.append(epoch_loss / (step + 1))

        if (epoch+1 ) % val_interval == 0:
            unet.eval()
            val_loss = 0
            with torch.no_grad():
                for val_step, batch in enumerate(val_loader, start=1):
                    if dataset_name=='cifar':
                        images = batch[0].to(device)
                        class_labels = batch[1].to(device)
                        with autocast(enabled=True):
                            z_mu, z_sigma = autoencoderkl.encode(images)
                            z, _ = autoencoderkl.sampling(z_mu, z_sigma)
                            noise = torch.randn_like(z).to(device)
                            timesteps = torch.randint(0, inferer.scheduler.num_train_timesteps, (z.shape[0],), device=z.device).long()
                            noise_pred = inferer(
                                inputs=images, diffusion_model=unet, noise=noise, timesteps=timesteps, autoencoder_model=autoencoderkl,
                                class_labels=class_labels
                            )
                    elif dataset_name=='CUB':
                        images = batch.to(device)
                        with autocast(enabled=True):
                            # reparam
                            # z_mu, z_sigma = autoencoderkl.encode(images)
                            # z, _ = autoencoderkl.sampling(z_mu, z_sigma)
                            
                            # only mu
                            # z, _ = autoencoderkl.encode(images)
                            
                            # PGM
                            z_mu, z_sigma = autoencoderkl.encode(images.to(device))
                            z = torch.concat([z_mu,z_sigma],dim=1)
                            
                            noise = torch.randn_like(z).to(device)
                            timesteps = torch.randint(0, inferer.scheduler.num_train_timesteps, (z.shape[0],), device=z.device).long()
                            noise_pred = inferer(
                                inputs=images, diffusion_model=unet, noise=noise, timesteps=timesteps, autoencoder_model=autoencoderkl,
                                # class_labels=class_labels
                            )
                    
                    loss = F.mse_loss(noise_pred.float(), noise.float())

                    val_loss += loss.item()
            val_loss /= val_step
            
            # if val_loss<best_val:
            #     best_val=val_loss
            torch.save(unet, f'ckpt/{model_name}_ldim{atgs.ldim}_DPM_{epoch}.pt')
                    
            val_losses.append(val_loss)
            print(f"Epoch {epoch} val loss: {val_loss:.4f}")

    
            
    progress_bar.close()


    if directory is None:
        shutil.rmtree(root_dir)


if __name__ == "__main__":
    args = parse_args()
    main(args)