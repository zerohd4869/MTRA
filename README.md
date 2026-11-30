# MTRA

This repository contains the official code for the ACL 2026 paper "[Multi-Task Representation Alignment on Language Understanding: A Mutual Information Perspective](https://aclanthology.org/2026.acl-long.2120.pdf)". It also includes implementations of [**VIPMTL** (ACL 2025)](https://aclanthology.org/2025.acl-long.975/) and [**InfoMTL** (AAAI 2025)](https://ojs.aaai.org/index.php/AAAI/article/view/33899).

## Highlights

MTRA is an information-theoretic multi-task representation learning framework that integrates task-specific alignment and self-alignment to alleviate task interference. Experiments on TweetEval and AffectEval demonstrate its effectiveness and robustness under noisy-label and limited-data settings.

## Quick Start

### 1. Data and model preparation

- **Data:** The preprocessed TweetEval and AffectEval datasets are provided in `data/`.
- **Training:** Download [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base) to `ptms/roberta-base/`.
- **Evaluation:** Download the trained [MTRA checkpoints](https://drive.google.com/file/d/16EM1bY2G8shKqtxUV-uAdrK0fgzmTlQZ/view?usp=sharing) and extract them into `checkpoints/mtra_tweeteval/` and `checkpoints/mtra_affecteval/`, respectively.

### 2. Install dependencies

```bash
# env: Python 3.7.16, Tesla A100 80GB
pip install -r mtl_requirements.txt
```

### 3. Evaluate trained models

```bash
# TweetEval
BENCHMARK=tweeteval CHECKPOINT=./checkpoints/mtra_tweeteval/epoch.pkl \
    bash scripts/mtra_test_roberta.sh

# AffectEval
BENCHMARK=affecteval CHECKPOINT=./checkpoints/mtra_affecteval/epoch.pkl \
    bash scripts/mtra_test_roberta.sh
```

No retraining or separate RoBERTa weights are required if the checkpoint directory contains the model configuration and tokenizer files. Set `CUDA_VISIBLE_DEVICES=""` for CPU evaluation.

### 4. Train models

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

The scripts search the hyperparameter ranges reported in the respective papers by default. Set `MODE=reproduce` to use the reported RoBERTa configuration and `SEEDS` to customize the random seeds.

## Additional Recipes

**Apply to a new task/dataset**

1. Place `train.csv`, `dev.csv`, and `test.csv` in `data/new_dataset/`.
2. Create `datasets/new_dataset.py` following `datasets/tweeteval_emotion.py` (classification) or `datasets/emobank.py` (regression). Define the label space or regression target dimensions and retain the expected input fields (`id`, `sentence1`, `sentence2`, `label`).
3. Register `new_dataset` in the `Task` enum in `task.py`. For regression, also add it to the regression task list in `define_dataset_config()`.
4. Adapt a training script in `scripts/` by adding `new_dataset` to `--fine_tune_task`. Set `--task_type` to `cls`, `res`, or `multi` for classification, regression, or mixed tasks, respectively.

The main MTRA hyperparameters are `mine_weight` (β: 0.1, 1, 2) and `at_epsilon` (ε: 0.1, 1, 5). Other hyperparameters can be adjusted for the new tasks.

## Citation


If you find this repository useful, please cite the corresponding papers:

```bibtex
@inproceedings{hu2026mtra,
  title     = {Multi-Task Representation Alignment on Language Understanding: A Mutual Information Perspective},
  author    = {Hu, Dou and Wei, Lingwei and Xiao, Hongjiang and Hu, Songlin and Zhang, Yuan},
  booktitle = {ACL},
  pages     = {45722--45740},
  year      = {2026}
}

@inproceedings{hu2025vipmtl,
  title     = {Impartial Multi-task Representation Learning via Variance-invariant Probabilistic Decoding},
  author    = {Hu, Dou and Wei, Lingwei and Zhou, Wei and Hu, Songlin},
  booktitle = {ACL},
  pages     = {19883--19897},
  year      = {2025}
}

@inproceedings{hu2025infomtl,
  title     = {An Information-theoretic Multi-task Representation Learning Framework for Natural Language Understanding},
  author    = {Hu, Dou and Wei, Lingwei and Zhou, Wei and Hu, Songlin},
  booktitle = {AAAI},
  pages     = {17276--17286},
  year      = {2025}
}
```
```
