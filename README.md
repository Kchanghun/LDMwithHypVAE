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
```
python train_autoencoderKL.py
```

## Stage 2 : Training Latent Diffusion Models
```
python train_latentdiffusionmodels.py
```