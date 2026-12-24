#!/bin/sh

python generated_latent.py --device_num 0 --dataset_name mednist --ldim 3 --if_euclidean True --gen_num 500 --n_neighbors 15 --min_dist 0.2 --umap_for latent;
python generated_latent.py --device_num 0 --dataset_name mednist --ldim 3 --if_euclidean True --gen_num 1000 --n_neighbors 15 --min_dist 0.2 --umap_for latent;
python generated_latent.py --device_num 0 --dataset_name mednist --ldim 3 --if_euclidean True --gen_num 2000 --n_neighbors 15 --min_dist 0.2 --umap_for latent;
python generated_latent.py --device_num 0 --dataset_name mednist --ldim 3 --if_euclidean True --gen_num 4000 --n_neighbors 15 --min_dist 0.2 --umap_for latent;
# python generated_latent.py --device_num 0 --dataset_name mednist --ldim 3 --if_euclidean True --gen_num 8000 --n_neighbors 15 --min_dist 0.2 --umap_for latent;

python generated_latent.py --device_num 0 --dataset_name mednist --ldim 3 --if_euclidean False --gen_num 500 --n_neighbors 15 --min_dist 0.2 --umap_for latent;
python generated_latent.py --device_num 0 --dataset_name mednist --ldim 3 --if_euclidean False --gen_num 1000 --n_neighbors 15 --min_dist 0.2 --umap_for latent;
python generated_latent.py --device_num 0 --dataset_name mednist --ldim 3 --if_euclidean False --gen_num 2000 --n_neighbors 15 --min_dist 0.2 --umap_for latent;
python generated_latent.py --device_num 0 --dataset_name mednist --ldim 3 --if_euclidean False --gen_num 4000 --n_neighbors 15 --min_dist 0.2 --umap_for latent;
# python generated_latent.py --device_num 0 --dataset_name mednist --ldim 3 --if_euclidean False --gen_num 8000 --n_neighbors 15 --min_dist 0.2 --umap_for latent;

