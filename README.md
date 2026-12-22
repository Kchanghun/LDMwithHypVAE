# LDMwithHypVAE

## Create Conda Env
```
conda create -n ldm_hypvae python=3.9.25;
conda activate ldm_hypvae;
pip install -r requirements.txt;
```

## Download and Preprocess CUB data
```
mkdir data ;
mkdir data/CUB  ;
wget https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz  ;
mv CUB_200_2011.tgz ./data/CUB/  ;
python preprocessing.py
```

## Stage 1 : Training VAE
### Handwritten Digit MNIST
```
# Euclidean VAE
python train_autoencoderKL.py --device_num 0 --dataset_name mnist --n_epochs 100 --batch_size 64 --if_euclidean True --ldim 3
```
```
# Hyperbolic VAE
python train_autoencoderKL.py --device_num 0 --dataset_name mnist --n_epochs 100 --batch_size 64 --if_euclidean False --c -1.5 --ldim 3
```
### Fasion MNIST
```
# Euclidean VAE
python train_autoencoderKL.py --device_num 0 --dataset_name fasion_mnist --n_epochs 100 --batch_size 64 --if_euclidean True --ldim 3
```
```
# Hyperbolic VAE
python train_autoencoderKL.py --device_num 0 --dataset_name fasion_mnist --n_epochs 100 --batch_size 64 --if_euclidean False --c -1.5 --ldim 3
```
### Cifar10
```
# Euclidean VAE
python train_autoencoderKL.py --device_num 0 --dataset_name cifar --n_epochs 250 --batch_size 64 --if_euclidean True --ldim 4
```
```
# Hyperbolic VAE
python train_autoencoderKL.py --device_num 0 --dataset_name cifar --n_epochs 250 --batch_size 64 --if_euclidean False --c -1.5 --ldim 4
```
### CUB
```
# Euclidean VAE
python train_autoencoderKL.py --device_num 0 --dataset_name CUB --n_epochs 500 --batch_size 64 --if_euclidean True --ldim 8
```
```
# Hyperbolic VAE
python train_autoencoderKL.py --device_num 0 --dataset_name CUB --n_epochs 500 --batch_size 64 --if_euclidean False --c -1.5 --ldim 8
```


## Stage 2 : Training Latent Diffusion Models
```
python train_latentdiffusionmodels.py --device_num 1 --dataset_name fasion_mnist --n_epochs 500 --batch_size 256 --if_euclidean True --ldim 3
```