# Drift of a Signal-Propagation Statistic During Training

Code and raw results for the paper

> **Drift of a Signal-Propagation Statistic During Training: Measurement, Control, and Relation to Criticality**
> Soham Choudhuri and Jagannath Mondal
> *Submitted to PRX Intelligence*

The repository contains

* the training code: GELU MLPs and three ResNet-18 variants, the variance-ratio estimator χ̂_V and the regularizer that holds it near 1;
* a diagnostic script that compares χ̂_V with the mean-field estimator χ̂_MF and the exact layer-Jacobian gain during training;
* one script per experiment, with the exact λ values and seeds used in the paper;
* the raw output of all 144 training runs behind the paper (final metrics plus the per-epoch history of loss, test accuracy, GNV and χ̂_V), and of the two diagnostic runs;
* a script that rebuilds the paper's tables and the paired *t*-test from these results in a few seconds, without a GPU.

---

## Repository layout

```
.
├── src/
│   ├── train.py            train one configuration (one or more seeds)
│   ├── models.py           MLP, ResNet-18 (BatchNorm / GroupNorm / no normalization)
│   ├── chi_estimation.py   χ̂_V estimator (forward hooks)
│   ├── diagnose_mf.py      χ̂_V vs mean-field χ̂_MF and exact Jacobian gain (Sec. III.D)
│   ├── criticality.py      criticality regularizer and λ(t) schedule
│   └── logger.py           copies terminal output to a .txt log
├── scripts/                one shell script per experiment (exact λ grid and seeds)
├── analysis/
│   └── make_tables.py      rebuilds Tables I–IV, the t-test and the GNV changes
├── results/                raw JSON output of every run, one folder per experiment
├── tests/
│   └── smoke_test.py       one-epoch check of every architecture on random data
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/soham2-4/criticality-drift-deep-learning.git
cd criticality-drift-deep-learning
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/smoke_test.py         # about a minute on a CPU
```

The code was run with Python 3.12 and PyTorch 2.x on a single GPU. It also runs on a CPU, but the full experiments are impractical there. CIFAR-10 and CIFAR-100 are downloaded automatically by torchvision into `./data` (change this with `--data_dir`).

## Experiments

Every run uses AdamW (lr 3×10⁻⁴, weight decay 10⁻⁴), batch size 256, 200 epochs, cosine learning-rate annealing, gradient clipping at norm 1, random-crop and horizontal-flip augmentation, and the warm-up schedule λ(t) = λ_max (1 − e^(−t/τ)) with τ = 5 epochs.

| Experiment | Script | Results folder | Runs | Paper |
|---|---|---|---|---|
| χ̂_V vs mean-field χ̂_MF, MLP-6L, CIFAR-100 | `scripts/run_diagnostic_mf.sh` | `results/diagnostic_mlp6_cifar100/` | λ ∈ {0, 50}, 1 seed | Table I, Fig. 1 |
| MLP-6L, CIFAR-10 | `scripts/run_mlp6_cifar10.sh` | `results/mlp6_cifar10/` | λ ∈ {0, 0.1, 1, 5}, 5 seeds each | Table II, Fig. 2a |
| MLP-6L, CIFAR-100 | `scripts/run_mlp6_cifar100.sh` | `results/mlp6_cifar100/` | 23 values of λ from 0 to 110; λ ∈ {0, 5, 50, 100} with 5 seeds, the rest 1 seed | Tables II–III, Figs. 2b, 3 |
| MLP-10L, CIFAR-10 | `scripts/run_mlp10_cifar10.sh` | `results/mlp10_cifar10/` | 25 values of λ from 0 to 115, 1 seed | Table II, Fig. 4 |
| MLP-10L, CIFAR-100 | `scripts/run_mlp10_cifar100.sh` | `results/mlp10_cifar100/` | 25 values of λ from 0 to 115, 1 seed | Table II, Fig. 4 |
| ResNet-18 + BatchNorm, CIFAR-100 | `scripts/run_resnet18_cifar100.sh` | `results/resnet18_cifar100/` | 8 values of λ from 0 to 500, 1 seed | Table IV, Fig. 5 |
| ResNet-18 + GroupNorm, CIFAR-100 | `scripts/run_resnet18gn_cifar100.sh` | `results/resnet18gn_cifar100/` | 9 values of λ from 0 to 100, 1 seed | Table IV, Fig. 5 |
| ResNet-18, no normalization, CIFAR-100 | `scripts/run_resnet18nobn_cifar100.sh` | `results/resnet18nobn_cifar100/` | 18 values of λ from 0 to 150, 1 seed | Table IV, Fig. 5 |

Run a whole experiment from the repository root. Pass `--out_dir` so the stored results are not overwritten:

```bash
bash scripts/run_mlp6_cifar100.sh --out_dir my_runs/mlp6_cifar100
```

or train a single configuration:

```bash
python src/train.py --arch mlp --n_hidden 6 --dataset cifar100 \
    --lambda_max 50 --seeds 0 1 2 3 4 --out_dir my_runs/mlp6_cifar100
```

`--arch` is one of `mlp`, `resnet18`, `resnet18nobn` or `resnet18gn`. `--n_hidden` sets the MLP depth (6 or 10). `--lambda_max 0` gives the unregularized baseline. `python src/train.py --help` lists all options.

## Reproducing the tables from the stored results

```bash
python analysis/make_tables.py               # print Tables I–IV, t-test, GNV changes
python analysis/make_tables.py --csv tables  # also write them as CSV files
```

This reads only `results/` and needs no GPU or dataset download. It prints, among other things, the paired two-sided *t*-test for MLP-6L on CIFAR-100 (λ = 50 vs. λ = 0, five matched seeds): t(4) = 4.76, p = 0.009.

## Result files

Each run of `train.py` writes `<tag>.json` and a terminal log `<tag>.txt`. The tag is `<arch>_<dataset>_lam<λ_max>`, e.g. `mlp6_cifar100_lam50.0`. The JSON has the structure

```json
{
  "summary": {"acc_mean": ..., "acc_std": ..., "gnv_mean": ..., "gnv_std": ...,
              "chi_mean": ..., "chi_std": ..., "config": { all command-line options }},
  "runs": [
    {"seed": 0, "final_acc": ..., "final_gnv": ..., "final_chi": ...,
     "history": {"loss": [200 values], "acc": [...], "gnv": [...], "chi": [...]}},
    ...
  ]
}
```

Accuracies are in percent on the test set. Standard deviations are population standard deviations over seeds (`numpy.std`, ddof = 0). The terminal logs of the original runs are not included, because the JSON files hold the same numbers.

The diagnostic runs (`results/diagnostic_mlp6_cifar100/`) were made with `src/diagnose_mf.py`, which trains with the same code and protocol (data held in memory, with the same random-crop and flip augmentation) and additionally records, after every epoch and per layer, χ̂_V, χ̂_MF, the exact layer-Jacobian gain χ̂_J, a random-direction Jacobian-vector estimate of it, the weight term, the GELU slope term, the variance ratio and every weight matrix's Frobenius norm.

The MLP results were produced by an earlier version of `train.py` in which the depth was fixed in the code rather than passed as `--n_hidden`. Their stored `config` therefore has no `n_hidden` entry; the folder name gives the depth. The code in `src/` reproduces those runs: for every architecture it gives output identical to the version that generated the results, checked on a fixed input and seed on a CPU.

## What the code computes

**χ̂_V estimator** (`src/chi_estimation.py`), Eq. (4) of the paper. Statistics are measured with forward hooks on test batches and averaged over layers and batches: 5 batches after each epoch, 10 for the final value.

* MLP, for each `nn.Linear` layer that feeds a GELU (input layer and hidden layers), with input *h* and output *z = W h + b*:
  χ̂_V,l = (‖W‖²_F / N_in) · Var(z) / Var(h).
  This is not the mean-field susceptibility. The mean-field estimator of Eq. (5), χ̂_MF,l = (‖W‖²_F / N_out) · mean GELU′(z)², is computed by `src/diagnose_mf.py`; in trained networks the two differ by more than an order of magnitude (Sec. III.D of the paper). The diagnostic JSON files store χ̂_MF and the exact gain χ̂_J divided by N_in (`eq4_chi`, `jac_chi`); multiply by N_in/N_out (6 for the 3072→512 input layer, 1 for the hidden layers) to get the per-unit values used in the paper, as `analysis/make_tables.py` does.
* ResNet-18, for each of the eight residual blocks with input *h*_in and output *h*_out:
  χ̂_res = Var(*h*_out − *h*_in) / Var(*h*_in) for blocks whose input and output have the same shape, and Var(*h*_out) / Var(*h*_in) for the three downsampling blocks.

Var(·) is the variance of each unit over the batch, averaged over units.

**Regularizer** (`src/criticality.py`). L_crit = (1/L) Σ_l (χ̂_l − 1)², added to the cross-entropy as λ(t) L_crit. The variance ratio is read during the training forward pass and treated as a constant, so the penalty's gradient acts on ‖W‖²_F. For the MLP it acts on every hidden `nn.Linear` layer. For ResNet-18 it acts on every second `Conv2d` inside the residual stages, in module order.

**GNV** (`src/train.py`, `compute_gnv`). The variance, over all parameter tensors, of log ‖∂L_task/∂θ‖, averaged over three training batches.

## Citation

If you use this code, please cite

```bibtex
@article{choudhuri_mondal_criticality,
  title   = {Drift of a Signal-Propagation Statistic During Training:
             Measurement, Control, and Relation to Criticality},
  author  = {Choudhuri, Soham and Mondal, Jagannath},
  note    = {Submitted to PRX Intelligence},
  year    = {2026}
}
```

## Contact

Soham Choudhuri, Atria Centre of Excellence in AI & Decentralized Technologies, Atria University
Jagannath Mondal, Tata Institute of Fundamental Research, Hyderabad (jmondal@tifrh.res.in)
