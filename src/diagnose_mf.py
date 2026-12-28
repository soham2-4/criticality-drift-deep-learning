"""
diagnose_mf.py
--------------
Compares the variance-ratio estimator chi_V used in the experiments with the
mean-field estimator chi_MF of the paper (Sec. III.D, Table I, Fig. 1), for
MLP-6L on CIFAR-100, one seed.

Training follows src/train.py exactly (same model, optimizer, schedule,
clipping, regularizer, lambda schedule, GNV and chi_hat measurement), with the
data held in memory and augmented by vectorized random crop (zero padding 4)
and horizontal flip, the same transforms as torchvision's RandomCrop and
RandomHorizontalFlip.

Every epoch it also records, on the same 5 test batches the code's chi_hat uses:
  code_chi   (||W||^2/N_in) * Var(z)/Var(h)          what the paper's results used
  eq4_chi    (||W||^2/N_in) * mean GELU'(z)^2        the paper's Eq. (4)
  jac_chi    mean_i ||diag(GELU'(z_i)) W||_F^2 / N_in exact mean squared gain of
                                                     layer l (Linear + GELU)
  jvp_chi    mean ||J v||^2 / ||v||^2, v random Gaussian directions (checks jac_chi)
  w_term     ||W||^2/N_in;  slope_phi  mean GELU'(z)^2;  var_ratio  Var(z)/Var(h)
per layer and averaged over layers, plus ||W||_F of every weight matrix.
eq4_chi, jac_chi and jvp_chi are divided by N_in; the paper reports them per
unit (divided by N_out), i.e. multiplied by 6 for the 3072->512 input layer.
Final values use 10 test batches, as in train.py. The final weights are saved.

    python src/diagnose_mf.py --lambda_max 0  --out_dir results/diagnostic_mlp6_cifar100
    python src/diagnose_mf.py --lambda_max 50 --out_dir results/diagnostic_mlp6_cifar100

--data_dir is the folder that holds cifar-100-python/ (torchvision's download
layout; run src/train.py once with --dataset cifar100 to download it).
"""
import json, math, os, pickle, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MLP                                # noqa: E402
from criticality import CriticalityLoss, LambdaSchedule  # noqa: E402
from chi_estimation import measure_chi_on_loader      # noqa: E402

MEAN = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1)
STD = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.backends.cudnn.deterministic = True


def load_split(data_dir, split):
    d = pickle.load(open(os.path.join(data_dir, split), "rb"), encoding="latin1")
    x = torch.from_numpy(np.asarray(d["data"], dtype=np.uint8)).view(-1, 3, 32, 32)
    y = torch.tensor(d["fine_labels"], dtype=torch.long)
    return x, y


def normalize(x_uint8):
    return (x_uint8.float() / 255.0 - MEAN) / STD


def augment(x_uint8):
    """RandomCrop(32, padding=4) with zero fill + RandomHorizontalFlip(0.5)."""
    B = x_uint8.size(0)
    xp = torch.zeros(B, 3, 40, 40, dtype=torch.uint8)
    xp[:, :, 4:36, 4:36] = x_uint8
    oy = torch.randint(0, 9, (B,)); ox = torch.randint(0, 9, (B,))
    ar = torch.arange(32)
    rows = (oy[:, None] + ar)[:, None, :, None]
    cols = (ox[:, None] + ar)[:, None, None, :]
    out = xp[torch.arange(B)[:, None, None, None], torch.arange(3)[None, :, None, None], rows, cols]
    flip = torch.rand(B) < 0.5
    out[flip] = out[flip].flip(-1)
    return normalize(out)


class TrainLoader:
    def __init__(self, x, y, bs=256):
        self.x, self.y, self.bs = x, y, bs
    def __iter__(self):
        perm = torch.randperm(len(self.x))
        for i in range(0, len(perm), self.bs):
            idx = perm[i:i + self.bs]
            yield augment(self.x[idx]), self.y[idx]
    def __len__(self):
        return math.ceil(len(self.x) / self.bs)


class TestLoader:
    def __init__(self, x, y, bs=256):
        self.x, self.y, self.bs = normalize(x), y, bs
    def __iter__(self):
        for i in range(0, len(self.x), self.bs):
            yield self.x[i:i + self.bs], self.y[i:i + self.bs]


def gelu_prime(z):
    return 0.5 * (1 + torch.erf(z / math.sqrt(2))) + z * torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


@torch.no_grad()
def extra_metrics(model, loader, n_batches, n_dirs=8):
    model.eval()
    keys = ["code_chi", "eq4_chi", "jac_chi", "jvp_chi", "w_term", "slope_phi", "var_ratio"]
    L = len(model.layer_list)
    acc = {k: np.zeros(L) for k in keys}
    nb = 0
    for i, (x, _) in enumerate(loader):
        if i >= n_batches:
            break
        h = x.view(x.size(0), -1)
        for l, lin in enumerate(model.layer_list):
            W = lin.weight
            n_in = W.shape[1]
            z = lin(h)
            gp2 = gelu_prime(z) ** 2
            w_term = (W.norm() ** 2 / n_in).item()
            var_ratio = (z.var(0).mean() / h.var(0).mean()).item()
            row_sq = (W ** 2).sum(1)                                  # ||W_j||^2
            jac = ((gp2 * row_sq).sum(1) / n_in).mean().item()        # ||D W||_F^2 / N_in
            V = torch.randn(n_in, n_dirs)
            Jv = gelu_prime(z)[:, :, None] * (W @ V)[None, :, :]      # B x N_out x dirs
            jvp = (Jv.pow(2).sum(1) / V.pow(2).sum(0)).mean().item()
            vals = dict(code_chi=w_term * var_ratio, eq4_chi=w_term * gp2.mean().item(), jac_chi=jac,
                        jvp_chi=jvp, w_term=w_term, slope_phi=gp2.mean().item(), var_ratio=var_ratio)
            for k in keys:
                acc[k][l] += vals[k]
            h = nn.functional.gelu(z)
        nb += 1
    out = {k: (acc[k] / nb).tolist() for k in keys}
    out.update({f"{k}_mean": float(np.mean(acc[k] / nb)) for k in keys})
    out["weight_fro"] = [float(lin.weight.norm()) for lin in model._linears]
    return out


@torch.no_grad()
def evaluate(model, loader):
    model.eval(); c = t = 0
    for x, y in loader:
        c += (model(x).argmax(1) == y).sum().item(); t += y.size(0)
    return 100.0 * c / t


def compute_gnv(model, loader, crit, n_batches=3):
    model.train(); g = []
    for i, (x, y) in enumerate(loader):
        if i >= n_batches:
            break
        model.zero_grad(); crit(model(x), y).backward()
        n = [p.grad.norm().log().item() for p in model.parameters() if p.grad is not None]
        g.append(float(np.var(n)))
    model.zero_grad()
    return float(np.mean(g))


def run(lam, out_dir, data_dir, seed=0, epochs=200, threads=1):
    torch.set_num_threads(threads)
    os.makedirs(out_dir, exist_ok=True)
    xtr, ytr = load_split(data_dir, "train"); xte, yte = load_split(data_dir, "test")
    tr, te = TrainLoader(xtr, ytr), TestLoader(xte, yte)
    set_seed(seed)
    model = MLP(3072, 512, 6, 100, activation="gelu")
    crit = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_c = lam > 0
    crit_fn = CriticalityLoss(model.layer_list) if use_c else None
    lam_fn = LambdaSchedule(lam, tau=5.0)
    tag = f"mlp6_cifar100_lam{float(lam)}_diag"
    path = os.path.join(out_dir, tag + ".json")
    rec = {"config": dict(arch="mlp", n_hidden=6, dataset="cifar100", lambda_max=lam, seed=seed, epochs=epochs,
                          lr=3e-4, weight_decay=1e-4, batch_size=256, tau=5.0),
           "init": extra_metrics(model, te, 5), "epochs": []}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train(); l_ = lam_fn(epoch); el, nb = 0.0, 0
        for x, y in tr:
            opt.zero_grad()
            total = crit(model(x), y)
            if use_c and l_ > 0:
                L_c, _ = crit_fn()
                total = total + l_ * L_c
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); el += total.item(); nb += 1
        sched.step()
        e = {"epoch": epoch, "loss": el / nb, "acc": evaluate(model, te), "gnv": compute_gnv(model, tr, crit),
             "chi_estimator": measure_chi_on_loader(model, te, "cpu", n_batches=5)}
        e.update(extra_metrics(model, te, 5))
        rec["epochs"].append(e)
        if epoch % 10 == 0 or epoch == 1:
            print(f"lam={lam:g} ep {epoch:3d} acc {e['acc']:.2f} code {e['code_chi_mean']:.3f} "
                  f"eq4 {e['eq4_chi_mean']:.3f} jac {e['jac_chi_mean']:.3f} ({(time.time()-t0)/60:.1f} min)", flush=True)
            json.dump(rec, open(path, "w"))
    if use_c:
        crit_fn.remove()
    rec["final"] = {"acc": evaluate(model, te), "gnv": compute_gnv(model, tr, crit),
                    "chi_estimator": measure_chi_on_loader(model, te, "cpu", n_batches=10)}
    rec["final"].update(extra_metrics(model, te, 10))
    rec["minutes"] = (time.time() - t0) / 60
    json.dump(rec, open(path, "w"))
    torch.save(model.state_dict(), os.path.join(out_dir, tag.replace("_diag", "_final_weights") + ".pt"))
    print("done", path, f"{rec['minutes']:.1f} min", flush=True)
    return rec


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lambda_max", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="results/diagnostic_mlp6_cifar100")
    ap.add_argument("--threads", type=int, default=torch.get_num_threads())
    a = ap.parse_args()
    run(a.lambda_max, a.out_dir, os.path.join(a.data_dir, "cifar-100-python"), a.seed, a.epochs, a.threads)
