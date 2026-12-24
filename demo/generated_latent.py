import numpy as np
import sklearn.datasets
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3D
import umap
import torchvision
import torch

from torch.utils import data
from torch.utils.data import Subset
from torchvision.transforms import ToTensor
import glob
import cv2
from torchvision import datasets
import torchvision.transforms as transforms

from torch.cuda.amp import autocast

import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm


import sys
sys.path.append('../')
from inferers import LatentDiffusionInferer
from nets import AutoencoderKL,DiffusionModelUNet, Distribution
from schedulers import DDPMScheduler, PNDMScheduler, NoiseSchedules, Scheduler
from utils.dataloader import get_dataloader
from utils.geodesic import geodesic_gaussian_manifold

from matplotlib import colors

from monai.utils import set_determinism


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
        default='mednist',
        required=True,
        help="name of dataset",
    )
    parser.add_argument(
        "--ldim",
        type=int,
        default=3,
        required=True,
        help="dimension of latent",
    )
    parser.add_argument(
        "--if_euclidean",
        type=str_to_bool,
        default=True,
        # required=True,
        help="whether the vae geometry is euclidean",
    )
    parser.add_argument(
        "--gen_num",
        type=int,
        default=1000,
        required=True,
        help="The number of generated latents",
    )

    parser.add_argument(
        "--n_neighbors",
        type=int,
        default=15,
        help="umap n_neighbors",
    )
    
    parser.add_argument(
        "--min_dist",
        type=float,
        default=0.2,
        help="umap min_dist",
    )
    
    parser.add_argument(
        "--umap_for",
        type=str,
        default='latent',
        help="type for umap",
    )
    
    
    return parser.parse_args()

def main(args: argparse.Namespace) -> None:
    
    
    dataset_name = args.dataset_name
    device = f"cuda:{args.device_num}"
    ldim = args.ldim
    if_euclidean = args.if_euclidean
    gen_num = args.gen_num

    if if_euclidean:
        save_file = f'{dataset_name}_Euc_ldim{ldim}_gen{gen_num}.npz'
    else:
        save_file = f'{dataset_name}_PGM_ldim{ldim}_gen{gen_num}.npz'
    print(save_file)
    
    set_determinism(42)
    batch_size = 256
    root_dir = f"../data"
    
    train_ds, val_ds, train_loader, val_loader = get_dataloader(root_dir,dataset_name,batch_size)

    def inverse_transform(x,dataset_name='mnist'):
        if dataset_name=='CUB':
            return x
        else:
            return x/2+0.5
        
    if dataset_name=='CUB' or dataset_name=='mednist':
        resolution = 16
    elif dataset_name=='cifar':
        resolution = 8
    else:
        resolution = 7
        
    class Identity():
        def decode_stage_2_outputs(self,x):
            return x

    if if_euclidean:
        autoencoderkl = torch.load(f'../ckpt/ldm_EucNormal_{dataset_name}_ldim{ldim}_autoencoderKL.pt',weights_only=False)
        unet = torch.load(f'../ckpt/ldm_EucNormal_{dataset_name}_ldim{ldim}_DPM_249.pt',weights_only=False)
    else:
        autoencoderkl = torch.load(f'../ckpt/ldm_PGMNormal1.5_{dataset_name}_ldim{ldim}_autoencoderKL.pt',weights_only=False)
        unet = torch.load(f'../ckpt/ldm_PGMNormal1.5_{dataset_name}_ldim{ldim}_DPM_249.pt',weights_only=False)
        
    autoencoderkl = autoencoderkl.to(device)
    autoencoderkl.eval()
    unet = unet.to(device)
    unet.eval()

    latent_dim = ldim*2 if autoencoderkl.if_euclidean else ldim*3

    vis_train = True
    mu_embed = torch.empty((1,ldim,resolution,resolution))
    sigma_embed = torch.empty((1,ldim,resolution,resolution))
    concat_latent = torch.empty((1,ldim if if_euclidean else ldim*2 ,resolution,resolution))

    with torch.no_grad():
        for val_step, batch in tqdm(enumerate(train_loader if vis_train else val_loader, start=1)):
        # for val_step, batch in tqdm(enumerate(val_loader, start=1)):
            if dataset_name=='mednist':
                images = batch['image'].to(device).as_tensor()
            elif dataset_name=='CUB':
                images = batch.to(device)
            else:
                images = batch[0].to(device)
            
            # ++++++++++++++++++++++
            # get mu and sigma
            z_mu, z_sigma = autoencoderkl.encode(images)
            if if_euclidean:
                z_latent = z_mu + torch.randn_like(z_sigma)*z_sigma
            else:
                variational = Distribution(z_mu, torch.log(z_sigma)*2,autoencoderkl.c)
                
                z_latent = variational.rsample(1)[0]
                z_mu, z_logvar = torch.split(z_latent,[z_latent.shape[1]//2,z_latent.shape[1]//2],dim=1)
                z_sigma = (z_logvar/2).exp()
                # z_mu = variational.normal_mu
                # z_sigma = (variational.normal_logvar / 2).exp()
            
            mu_embed = torch.concat([mu_embed, z_mu.clone().detach().cpu()],dim=0)
            sigma_embed = torch.concat([sigma_embed, z_sigma.clone().detach().cpu()],dim=0)
            concat_latent = torch.concat([concat_latent,z_latent.clone().detach().cpu()],dim=0)
    mu_embed = mu_embed[1:]
    sigma_embed = sigma_embed[1:]
    concat_latent = concat_latent[1:]
    
    # hyperbolic_embed_output = mu_embed.clone().detach().cpu().numpy()
    hyperbolic_embed_output = concat_latent.clone().detach().cpu().numpy()
    how_many = hyperbolic_embed_output.shape[0]
    hyperbolic_mapper = umap.UMAP(output_metric='hyperboloid',
                                    random_state=42,
                                    n_jobs=1,
                                    # digit
                                    # n_neighbors=15,
                                # min_dist=0.15
                                    # fashion
                                    # n_neighbors=30,
                                # min_dist=0.3
                                    # cifar
                                n_neighbors=args.n_neighbors,
                                min_dist=args.min_dist,
                                ).fit(hyperbolic_embed_output.reshape(how_many,-1))

    x = hyperbolic_mapper.embedding_[:, 0]
    y = hyperbolic_mapper.embedding_[:, 1]
    z = np.sqrt(1 + np.sum(hyperbolic_mapper.embedding_**2, axis=1))

    # embedding results
    disk_x = x / (1 + z)
    disk_y = y / (1 + z)


    # scheduler = DDIMScheduler(num_train_timesteps=1000,schedule='linear_beta',beta_start=0.0001,beta_end=0.02,clip_sample=False,)

    # scheduler = DDPMScheduler(num_train_timesteps=1000, schedule="linear_beta", beta_start=0.0001, beta_end=0.02,clip_sample=False,)

    scheduler = PNDMScheduler(num_train_timesteps=1000,schedule='linear_beta', beta_start=0.0001, beta_end=0.02,skip_prk_steps=True)

    scheduler.set_timesteps(num_inference_steps=500)
    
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
                else:
                    z = autoencoderkl.encode_stage_2_inputs(check_data[0].to(device))
                
                if idx==0:
                    temp_z = z
                else:
                    temp_z = torch.concat([temp_z,z])
                

    scale_factor = (1 / torch.std(temp_z.flatten(1),dim=1)).mean()
    inferer = LatentDiffusionInferer(scheduler, scale_factor=scale_factor, geometry_type='Euc' if if_euclidean else 'PGM')
    
    per_iteration = 500
    iteration = gen_num//per_iteration

    concat_image = torch.empty((1,latent_dim,resolution,resolution))
    with torch.no_grad():
        for _ in range(iteration):
            noise = torch.randn((per_iteration,latent_dim, resolution, resolution))
            noise = noise.to(device)

            with torch.no_grad():
                # image = inferer.sample(
                #     input_noise=noise,
                #     diffusion_model=unet,
                #     scheduler=scheduler,
                #     save_intermediates=False,
                #     intermediate_steps=100,
                #     autoencoder_model=autoencoderkl,
                #     class_labels=torch.tensor([[i]*10 for i in range(10)]).flatten().to(device),
                # )
                
                image = inferer.sample(
                    input_noise=noise,
                    diffusion_model=unet,
                    scheduler=scheduler,
                    save_intermediates=False,
                    # intermediate_steps=100,
                    autoencoder_model=Identity(),
                    # class_labels=torch.tensor([[i]*per_class for i in range(class_num)]).flatten().to(device),
                    only_latents=True,
                )
                # image = autoencoderkl.decode(image)
            concat_image = torch.concat([concat_image,image.clone().detach().cpu()],dim=0)
    concat_image = concat_image[1:]
    
    if inferer.geometry_type=='PGM':
        z_mu, z_log_var = torch.split(
            concat_image.to(device) / inferer.scale_factor,
            [concat_image.shape[1]//3*2,concat_image.shape[1]//3],
            dim=1
        )
    else:
        z_mu, z_log_var = torch.split(
            concat_image.to(device) / inferer.scale_factor,
            [concat_image.shape[1]//2,concat_image.shape[1]//2],
            dim=1
        )
    latent, _ = autoencoderkl.sampling(z_mu,(z_log_var*0.5).exp())
    
    how_many = latent.shape[0]
    added_mapper = hyperbolic_mapper.transform(latent.clone().detach().cpu().reshape(how_many,-1))
    
    
    x = added_mapper[:, 0]
    y = added_mapper[:, 1]
    z = np.sqrt(1 + np.sum(added_mapper**2, axis=1))

    added_disk_x = x / (1 + z)
    added_disk_y = y / (1 + z)
    
    np.savez(save_file,embed_disk_x=disk_x,embed_disk_y=disk_y,gen_disk_x=added_disk_x,gen_disk_y=added_disk_y)
    
    
    
if __name__ == "__main__":
    args = parse_args()
    main(args)