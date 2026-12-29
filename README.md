# 3d-plant

## Installation

Requirements

- Python 3.8
- Pytorch 1.12.1
- CUDA 11.3
- torchvision 0.13.1+cu113
- torchaudio 0.12.1+cu113
- torch-scatter 2.0.9
- spconv-cu113 2.3.5
- transformers 4.31.0
- gorilla-core 0.2.7.8

The following installation suppose `python=3.8`, `pytorch=1.12.1` and `cuda=11.3`. `nvcc` and `g++` must be on `PATH`.

- Create a conda virtual environment

```bash
conda create -n 3d-gres python=3.8 -y
conda activate 3d-gres
```

- Clone the repository

```bash
git clone https://github.com/zwh-zj/3d-plant.git
cd 3d-plant
```

- Install the dependencies

Install **Pytorch 1.12.1**

```bash
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
pip install torch-scatter==2.0.9 -f https://data.pyg.org/whl/torch-1.12.1+cu113.html
pip install spconv-cu113==2.3.5
pip install -r requirements.txt
```

Check that this interpreter can see the GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The expected output starts with `1.12.1+cu113 True`.

- Setup, Install mdin and pointgroup_ops.

```bash
python setup.py develop
cd gres_model/lib
python setup.py build_ext --inplace
cd ../..
```

`gres_model/lib/setup.py` skips the extension when CUDA is not available. This writes `gres_model/lib/pointgroup_ops/pointgroup_ops_ext*.so`.

- Compile pointnet++

```bash
cd pointnet2
python setup.py build_ext --inplace
cd ..
```

This writes `pointnet2/_ext*.so`.

Importing `pointgroup_ops` needs `gres_model/lib` on `PYTHONPATH`. From the repository root:

```bash
export PYTHONPATH="$(pwd):$(pwd)/gres_model/lib${PYTHONPATH:+:$PYTHONPATH}"
```

On WSL, also add the Windows GPU driver library:

```bash
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## Training

Processed `.pth` files must already be under `data/crops3d/train`, `data/crops3d/val`, and `data/crops3d/test`.

```bash
bash scripts/train_crops3d.sh
```

## Inference

```bash
bash scripts/test_crops3d.sh checkpoints/plant.pth
```

The test command evaluates canonical queries. Append `structured` to evaluate the structured test set.

## Checkpoint

Pretrained weights are published as a GitHub Release asset (not in git).  
Experiment: `20261108_142047` (best epoch 27)

| Metric | Score |
| --- | --- |
| mIoU | 87.16 |
| Acc@0.25 | 92.81 |
| Acc@0.5 | 86.83 |

Download:

```bash
mkdir -p checkpoints
wget -O checkpoints/plant.pth https://github.com/zwh-zj/3d-plant/releases/latest/download/plant.pth
```

Release page: https://github.com/zwh-zj/3d-plant/releases

## Data

Dataset: https://github.com/zwh-zj/PlantText

## Text encoder

The model loads RoBERTa-base from `backbones/roberta-base/` with `local_files_only=True`.

Download the text encoder from https://huggingface.co/roberta-base and place it in that directory. The weight file is:

https://huggingface.co/roberta-base/resolve/main/pytorch_model.bin
