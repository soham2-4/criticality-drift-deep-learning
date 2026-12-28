"""
train.py
--------
Trains one configuration (architecture, dataset, lambda_max) for one or more
seeds and writes

    <out_dir>/<tag>.json   summary + per-seed per-epoch history
    <out_dir>/<tag>.txt    full terminal log

with tag = <arch>_<dataset>_lam<lambda_max>, e.g. mlp6_cifar100_lam50.0.

Examples
    # MLP-6L, CIFAR-100, regularized, five seeds
    python src/train.py --arch mlp --n_hidden 6 --dataset cifar100 \
        --lambda_max 50 --seeds 0 1 2 3 4 --out_dir results/mlp6_cifar100

    # ResNet-18 without normalization, CIFAR-100, baseline
    python src/train.py --arch resnet18nobn --dataset cifar100 \
        --lambda_max 0 --seeds 0 --out_dir results/resnet18nobn_cifar100
"""

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from chi_estimation import measure_chi_on_loader
from criticality import CriticalityLoss, LambdaSchedule
from logger import start_logging
from models import MLP, get_resnet18, get_resnet18_groupnorm, get_resnet18_nobn

DATASETS = {
    #            class               mean                      std                       classes
    "cifar10":  (datasets.CIFAR10,  (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010), 10),
    "cifar100": (datasets.CIFAR100, (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761), 100),
}


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True


def get_loaders(dataset, data_dir, batch_size=256, num_workers=4):
    Cls, mean, std, n_cls = DATASETS[dataset]
    tf_tr = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(mean, std)])
    tf_te = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    tr = DataLoader(Cls(data_dir, train=True, download=True, transform=tf_tr), shuffle=True, **kw)
    te = DataLoader(Cls(data_dir, train=False, download=True, transform=tf_te), shuffle=False, **kw)
    return tr, te, n_cls


def build_model(arch, n_hidden, n_cls, device):
    if arch == "mlp":
        m = MLP(3 * 32 * 32, 512, n_hidden, n_cls, activation="gelu")
    elif arch == "resnet18":
        m = get_resnet18(n_cls)
    elif arch == "resnet18nobn":
        m = get_resnet18_nobn(n_cls)
    elif arch == "resnet18gn":
        m = get_resnet18_groupnorm(n_cls)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    return m.to(device)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


def compute_gnv(model, loader, criterion, device, n_batches=3):
    """Variance over parameter tensors of log ||grad||, averaged over batches.
    All parameter tensors with a gradient are included (weights and biases)."""
    model.train()
    gnvs = []
    for i, (x, y) in enumerate(loader):
        if i >= n_batches:
            break
        x, y = x.to(device), y.to(device)
        model.zero_grad()
        criterion(model(x), y).backward()
        norms = [p.grad.norm().log().item() for p in model.parameters() if p.grad is not None]
        if len(norms) > 1:
            gnvs.append(float(np.var(norms)))
    model.zero_grad()
    return float(np.mean(gnvs)) if gnvs else 0.0


def train_one_run(args, seed, loaders=None):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if loaders is None:
        loaders = get_loaders(args.dataset, args.data_dir, args.batch_size, args.num_workers)
    tr, te, n_cls = loaders

    model = build_model(args.arch, args.n_hidden, n_cls, device)
    crit = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    use_c = args.lambda_max > 0
    crit_fn = CriticalityLoss(model.layer_list) if use_c else None
    lam_fn = LambdaSchedule(args.lambda_max, tau=args.tau)

    history = {"loss": [], "acc": [], "gnv": [], "chi": []}
    for epoch in range(1, args.epochs + 1):
        model.train()
        lam = lam_fn(epoch)
        ep_loss, nb = 0.0, 0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            total = crit(model(x), y)
            if use_c and lam > 0:
                L_c, _ = crit_fn()
                total = total + lam * L_c
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += total.item()
            nb += 1

        sched.step()
        acc = evaluate(model, te, device)
        gnv = compute_gnv(model, tr, crit, device)
        chi = measure_chi_on_loader(model, te, device, n_batches=5)
        history["loss"].append(ep_loss / nb)
        history["acc"].append(acc)
        history["gnv"].append(gnv)
        history["chi"].append(chi)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  [seed={seed}] Ep {epoch:3d}/{args.epochs}  loss={ep_loss/nb:.4f}"
                  f"  acc={acc:.2f}%  GNV={gnv:.3f}  chi={chi:.4f}  lam={lam:.5f}")

    if use_c:
        crit_fn.remove()
    final_acc = evaluate(model, te, device)
    final_gnv = compute_gnv(model, tr, crit, device)
    final_chi = measure_chi_on_loader(model, te, device, n_batches=10)
    return {"seed": seed, "final_acc": final_acc, "final_gnv": final_gnv,
            "final_chi": final_chi, "history": history}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", default="mlp", choices=["mlp", "resnet18", "resnet18nobn", "resnet18gn"])
    p.add_argument("--n_hidden", type=int, default=6, help="hidden layers (MLP only)")
    p.add_argument("--dataset", default="cifar100", choices=list(DATASETS))
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--lambda_max", type=float, default=0.0)
    p.add_argument("--tau", type=float, default=5.0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--out_dir", default="results")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args(argv)


def run_tag(args):
    arch_tag = f"mlp{args.n_hidden}" if args.arch == "mlp" else args.arch
    return f"{arch_tag}_{args.dataset}_lam{float(args.lambda_max)}"


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = run_tag(args)
    start_logging(os.path.join(args.out_dir, f"{tag}.txt"))

    print(f"\n{'=' * 60}\n{tag}\n{'=' * 60}")
    results = [train_one_run(args, s) for s in args.seeds]

    accs = [r["final_acc"] for r in results]
    gnvs = [r["final_gnv"] for r in results]
    chis = [r["final_chi"] for r in results]
    summary = {
        "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
        "gnv_mean": float(np.mean(gnvs)), "gnv_std": float(np.std(gnvs)),
        "chi_mean": float(np.mean(chis)), "chi_std": float(np.std(chis)),
        "config": vars(args),
    }
    out = os.path.join(args.out_dir, f"{tag}.json")
    with open(out, "w") as f:
        json.dump({"summary": summary, "runs": results}, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Acc : {np.mean(accs):.2f} ± {np.std(accs):.2f}%")
    print(f"GNV : {np.mean(gnvs):.4f} ± {np.std(gnvs):.4f}")
    print(f"chi : {np.mean(chis):.4f} ± {np.std(chis):.4f}")
    print(f"JSON: {out}")


if __name__ == "__main__":
    main()
