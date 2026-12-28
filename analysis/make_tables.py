"""
make_tables.py
--------------
Rebuilds the numbers in the paper's tables, the paired t-test and the
GNV changes from the JSON files in results/. Needs numpy and scipy only (no
GPU, no PyTorch, no data download).

    python analysis/make_tables.py                 # print everything
    python analysis/make_tables.py --csv tables/   # also write CSV files
"""

import argparse
import csv
import glob
import json
import os
import re

import numpy as np
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def load(exp):
    """{lambda_max: json} for one experiment folder."""
    out = {}
    for f in glob.glob(os.path.join(ROOT, exp, "*.json")):
        lam = float(re.search(r"_lam([0-9.]+)\.json$", f).group(1))
        with open(f) as fh:
            out[lam] = json.load(fh)
    return dict(sorted(out.items()))


def n_seeds(d):
    return len(d["runs"])


def fmt(mean, std, n, digits):
    return f"{mean:.{digits}f} ± {std:.{digits}f}" if n > 1 else f"{mean:.{digits}f} †"


def write_csv(path, header, rows):
    if path is None:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def table1(csv_dir):
    print("\nTABLE II  main MLP results (final epoch; mean ± std over seeds, † = one seed)")
    print(f"{'model':8s} {'data':5s} {'lam':>5s} {'chi_hat':>16s} {'acc (%)':>15s} {'gain (pp)':>9s}")
    picks = [("mlp6_cifar10", 5.0), ("mlp6_cifar100", 50.0),
             ("mlp10_cifar10", 75.0), ("mlp10_cifar100", 35.0)]
    rows = []
    for exp, lam_reg in picks:
        d = load(exp)
        base = d[0.0]["summary"]["acc_mean"]
        for lam in (0.0, lam_reg):
            s, n = d[lam]["summary"], n_seeds(d[lam])
            gain = "—" if lam == 0 else f"{s['acc_mean'] - base:+.2f}"
            model, data = exp.split("_")
            print(f"{model:8s} {data:5s} {lam:5g} {fmt(s['chi_mean'], s['chi_std'], n, 3):>16s}"
                  f" {fmt(s['acc_mean'], s['acc_std'], n, 2):>15s} {gain:>9s}")
            rows.append([model, data, lam, n, s["chi_mean"], s["chi_std"],
                         s["acc_mean"], s["acc_std"], "" if lam == 0 else s["acc_mean"] - base])
    write_csv(csv_dir and os.path.join(csv_dir, "table2_main.csv"),
              ["model", "dataset", "lambda_max", "n_seeds", "chi_mean", "chi_std",
               "acc_mean", "acc_std", "gain_pp"], rows)


def table2(csv_dir):
    print("\nTABLE III  MLP-6L CIFAR-100 lambda sweep (all 23 operating points)")
    d = load("mlp6_cifar100")
    rows = []
    for lam, j in d.items():
        s, n = j["summary"], n_seeds(j)
        print(f"  lam={lam:6g}  chi_hat={fmt(s['chi_mean'], s['chi_std'], n, 3):>16s}"
              f"  acc={fmt(s['acc_mean'], s['acc_std'], n, 2):>15s}")
        rows.append([lam, n, s["chi_mean"], s["chi_std"], s["acc_mean"], s["acc_std"]])
    write_csv(csv_dir and os.path.join(csv_dir, "table3_mlp6_cifar100_sweep.csv"),
              ["lambda_max", "n_seeds", "chi_mean", "chi_std", "acc_mean", "acc_std"], rows)


def table3(csv_dir):
    print("\nTABLE IV  normalization comparison, ResNet-18 CIFAR-100 (one seed each)")
    rows = []
    for exp, label in [("resnet18_cifar100", "ResNet+BN"), ("resnet18gn_cifar100", "ResNet+GN"),
                       ("resnet18nobn_cifar100", "ResNet-NoBN")]:
        d = load(exp)
        chis = np.array([j["summary"]["chi_mean"] for j in d.values()])
        accs = {lam: j["summary"]["acc_mean"] for lam, j in d.items()}
        best = max(accs, key=accs.get)
        base_chi, base_acc = d[0.0]["summary"]["chi_mean"], accs[0.0]
        rng = chis.max() - chis.min()
        print(f"  {label:12s} chi_res(base)={base_chi:.4f}  range={rng:.4f}"
              f" (lam {min(d):g}-{max(d):g})  acc(base)={base_acc:.2f}"
              f"  best={accs[best]:.2f} at lam={best:g} ({accs[best] - base_acc:+.2f})")
        rows.append([label, len(d), min(d), max(d), base_chi, rng, base_acc,
                     accs[best], best, accs[best] - base_acc])
    write_csv(csv_dir and os.path.join(csv_dir, "table4_normalization.csv"),
              ["model", "n_lambda", "lambda_min", "lambda_max", "chi_base", "chi_range",
               "acc_base", "acc_best", "lambda_best", "gain_pp"], rows)


def paired_test():
    print("\nPAIRED t-TEST  MLP-6L CIFAR-100, lam=50 vs lam=0, matched seeds")
    d = load("mlp6_cifar100")
    base = {r["seed"]: r["final_acc"] for r in d[0.0]["runs"]}
    reg = {r["seed"]: r["final_acc"] for r in d[50.0]["runs"]}
    seeds = sorted(set(base) & set(reg))
    diff = np.array([reg[s] - base[s] for s in seeds])
    t, p = stats.ttest_rel([reg[s] for s in seeds], [base[s] for s in seeds])
    print(f"  seeds {seeds}: gains (pp) {', '.join(f'{x:+.2f}' for x in diff)}")
    print(f"  mean gain {diff.mean():+.2f} pp, t({len(seeds) - 1}) = {t:.2f}, two-sided p = {p:.4f}")


def gnv_changes():
    print("\nGNV change at the selected lambda vs baseline (final epoch)")
    for exp, lam in [("mlp6_cifar10", 5.0), ("mlp6_cifar100", 50.0),
                     ("mlp10_cifar10", 75.0), ("mlp10_cifar100", 35.0)]:
        d = load(exp)
        g0, g1 = d[0.0]["summary"]["gnv_mean"], d[lam]["summary"]["gnv_mean"]
        print(f"  {exp:16s} GNV {g0:.4f} -> {g1:.4f}  ({100 * (g1 - g0) / g0:+.1f}%)")


def seed_spread():
    print("\nSeed-to-seed std of final chi_hat (5-seed configurations)")
    for exp in ["mlp6_cifar10", "mlp6_cifar100"]:
        for lam, j in load(exp).items():
            if n_seeds(j) > 1:
                print(f"  {exp:14s} lam={lam:5g}  std={j['summary']['chi_std']:.4f}")


def diagnostic():
    """Table I of the paper: variance-ratio vs mean-field estimator (one seed).

    The JSON files store chi_MF and chi_J divided by N_{l-1}; the paper uses the
    per-unit normalization of its Eq. (2), i.e. divided by N_l, which multiplies
    the 3072->512 input layer by 6 and leaves the square hidden layers unchanged.
    """
    d = os.path.join(ROOT, "diagnostic_mlp6_cifar100")
    if not os.path.isdir(d):
        return
    to_unit = [3072 / 512] + [1.0] * 5
    pu = lambda e, k: [v * f for v, f in zip(e[k], to_unit)]
    print("\nTABLE I  chi_V vs chi_MF (per unit), MLP-6L CIFAR-100, one seed")
    print(f"  {'':22s} {'chi_V':>7s} {'MF hid':>7s} {'MF in':>7s} {'J hid':>7s} {'J in':>7s}")
    rows = []
    for lam in (0.0, 50.0):
        with open(os.path.join(d, f"mlp6_cifar100_lam{lam}_diag.json")) as fh:
            r = json.load(fh)
        if lam == 0.0:
            rows.append(("initialization", r["init"]["code_chi_mean"], r["init"]))
        rows.append((f"lambda={lam:g}, epoch 200", r["final"]["chi_estimator"], r["final"]))
        recs = [r["init"]] + r["epochs"]
        hid_max = max(max(pu(e, "eq4_chi")[1:]) for e in recs)
        in_max = max(pu(e, "eq4_chi")[0] for e in recs)
        print(f"  (lambda={lam:g}: largest chi_MF over training, any hidden layer {hid_max:.3f},"
              f" input layer {in_max:.3f}; final accuracy {r['final']['acc']:.2f}%)")
    for name, v, e in rows:
        mf, jj = pu(e, "eq4_chi"), pu(e, "jac_chi")
        print(f"  {name:22s} {v:7.3f} {np.mean(mf[1:]):7.3f} {mf[0]:7.3f} {np.mean(jj[1:]):7.3f} {jj[0]:7.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=None, help="folder to write CSV tables into")
    a = p.parse_args()
    table1(a.csv)
    table2(a.csv)
    table3(a.csv)
    paired_test()
    gnv_changes()
    seed_spread()
    diagnostic()


if __name__ == "__main__":
    main()
