> The code is written in an attempt to be cross-compatible, but the results were compiled according to the following.

# Environment record — Paper 1

commit: 019abb1c97ade96314eb1195f08b1aa4fe14321f
tag:    paper1-experiments-frozen 
date:   2026-08-24T22:54:55-04:00

## Interpreter
python  3.14.4
exec    bin/python
platform Linux-7.0.0-22-generic-x86_64-with-glibc2.43
machine  x86_64

## Torch / CUDA
torch        2.13.0+cu130
cuda build   13.0
cudnn        92000
cuda avail   True
device count 4
  gpu0  NVIDIA GeForce RTX 4090  24080 MiB  cc8.9
  gpu1  NVIDIA GeForce RTX 4090  24077 MiB  cc8.9
  gpu2  NVIDIA GeForce RTX 4090  24080 MiB  cc8.9
  gpu3  NVIDIA GeForce RTX 4090  24080 MiB  cc8.9
allow_tf32 (matmul) default at import: False

## CPU
CPU(s): 48
Model name: AMD Ryzen Threadripper 7960X 24-Cores
Thread(s) per core: 2
Core(s) per socket: 24

## nvidia-smi
0, NVIDIA GeForce RTX 4090, 580.159.03, 24564 MiB
1, NVIDIA GeForce RTX 4090, 580.159.03, 24564 MiB
2, NVIDIA GeForce RTX 4090, 580.159.03, 24564 MiB
3, NVIDIA GeForce RTX 4090, 580.159.03, 24564 MiB

## Device-selection convention
src/train.py and src/eval.py: torch.device('cuda' if torch.cuda.is_available() else 'cpu')
Multi-GPU dispatch is by CUDA_VISIBLE_DEVICES per process; no DDP, no model parallelism.
Each run occupies one GPU. analysis/run_trains.sh and the pass5 launcher assign round-robin.
