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
from monai.apps import MedNISTDataset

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

def get_dataloader(root_dir='./data',dataset_name='mnist',batch_size=256):
    transform = transforms.Compose([
        transforms.ToTensor(), # 이미지를 텐서로 변환
        # transforms.Pad(padding=2 if 'mnist' in dataset_name else 0, fill=0.001, padding_mode="constant"),
        # transforms.Resize(32),
        transforms.Normalize((0.5,), (0.5))
        # transforms.Normalize((0.2860,), (0.3530,))
        
    ])

    if dataset_name=='CUB':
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
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, persistent_workers=True)
            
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
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=True, num_workers=4, persistent_workers=True)
            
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

            train_ds = Subset(full_train_dataset, indices[:split])
            val_ds = Subset(full_train_dataset, indices[split:])

            train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
            val_loader =  torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=True)
    

    return train_ds, val_ds, train_loader, val_loader
        