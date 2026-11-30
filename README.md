# MTRA

This repository contains the official code for the ACL 2026 paper "[Multi-Task Representation Alignment on Language Understanding: A Mutual Information Perspective](https://aclanthology.org/2026.acl-long.2120.pdf)". It also includes implementations of [**VIPMTL** (ACL 2025)](https://aclanthology.org/2025.acl-long.975/) and [**InfoMTL** (AAAI 2025)](https://ojs.aaai.org/index.php/AAAI/article/view/33899).

## Highlights

MTRA is an information-theoretic multi-task representation learning framework that integrates task-specific alignment and self-alignment to alleviate task interference. Experiments on TweetEval and AffectEval demonstrate its effectiveness and robustness under noisy-label and limited-data settings.

## Quick Start

### 1. Download the data and pre-trained model parameters

- Download the preprocessed TweetEval and AffectEval datasets (`data.zip`) and extract them into `data/`.
- Download the [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base) model parameters and place them in `ptms/roberta-base/`.
- Download the trained [MTRA checkpoints](https://drive.google.com/file/d/16EM1bY2G8shKqtxUV-uAdrK0fgzmTlQZ/view?usp=sharing) and place them in `checkpoints/mtra_tweeteval/` and `checkpoints/mtra_affecteval/`, respectively.

### 2. Install dependencies

```bash
# env: Python 3.7.16, Tesla A100 80GB
pip install -r mtl_requirements.txt
```

### 3. Run examples

```bash
export CUDA_VISIBLE_DEVICES=0
export MODEL_BASE=./ptms/roberta-base

# MTRA
bash scripts/mtra_tweeteval_roberta.sh
bash scripts/mtra_affecteval_roberta.sh

# VIPMTL
bash scripts/vipmtl_tweeteval_roberta.sh
bash scripts/vipmtl_affecteval_roberta.sh

# InfoMTL
bash scripts/infomtl_tweeteval_roberta.sh
```

The training scripts search the hyperparameter ranges reported in the respective papers by default. Use `MODE=reproduce` before any training command to run the reported RoBERTa configuration only. Set `SEEDS` to override the default three seeds.

### 4. Inference

Evaluate trained MTRA checkpoints without further training:

```bash
# TweetEval
BENCHMARK=tweeteval CHECKPOINT=./checkpoints/mtra_tweeteval/epoch.pkl \
    bash scripts/mtra_test_roberta.sh

# AffectEval
BENCHMARK=affecteval CHECKPOINT=./checkpoints/mtra_affecteval/epoch.pkl \
    bash scripts/mtra_test_roberta.sh
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{DBLP:conf/acl/HuWXHZ26,
  author       = {Dou Hu and
                  Lingwei Wei and
                  Hongjiang Xiao and
                  Songlin Hu and
                  Yuan Zhang},
  title        = {Multi-Task Representation Alignment on Language Understanding: {A}
                  Mutual Information Perspective},
  booktitle    = {{ACL} {(1)}},
  pages        = {45722--45740},
  publisher    = {Association for Computational Linguistics},
  year         = {2026}
}
```
