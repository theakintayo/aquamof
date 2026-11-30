"""Ensembles of the ORCHARD GPU runs (+ blend with the tree model) and a parity plot.
Usage: python ensemble.py      (expects runs/gpu_seed{0,1,2} and runs/gpu_v2_seed{0,1,2}/test_predictions.csv)
Weights are fixed at simple averages (nothing tuned on the test set)."""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error as MAE, r2_score as R2
sys.argv = ["x", "data/"]; exec(open("baseline.py").read().split("res = {")[0])   # reuse tree features
te = pd.read_csv("data/test.csv"); y = te.log_kh.values
load = lambda pfx: np.array([pd.read_csv(f"runs/{pfx}{s}/test_predictions.csv").pred_greedy.values for s in range(3)])
gpt6 = np.vstack([load("gpu_seed"), load("gpu_v2_seed")]).mean(0)
trees = make().fit(chem_plus(tr), tr.log_kh).predict(chem_plus(te))
res = {}
for name, p in [("GPT, 6-model ensemble", gpt6), ("Trees (v2 features)", trees), ("GPT ensemble + trees, 50/50", (gpt6 + trees) / 2)]:
    res[name] = dict(mae=round(MAE(y, p), 3), r2=round(R2(y, p), 3)); print(f"{name:30s} MAE {MAE(y,p):.3f}  R2 {R2(y,p):.3f}")
json.dump(res, open("runs/ensemble_metrics.json", "w"), indent=2)

fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
lo, hi = min(y.min(), gpt6.min()) - 0.3, max(y.max(), gpt6.max()) + 0.3
for ax, (name, p) in zip(axs, [("GPT, 6-model ensemble", gpt6), ("GPT ensemble + trees, 50/50", (gpt6 + trees) / 2)]):
    ax.scatter(y, p, s=9, alpha=0.45, color="#2b6cb0", edgecolors="none")
    ax.plot([lo, hi], [lo, hi], color="#444", lw=1)
    ax.fill_between([lo, hi], [lo - 1, hi - 1], [lo + 1, hi + 1], color="#999", alpha=0.15, lw=0, label="±1 order of magnitude")
    ax.set_title(f"{name}\nMAE {res[name]['mae']:.2f}   R² {res[name]['r2']:.2f}", fontsize=11)
    ax.set_xlabel("simulated log$_{10}$ K$_H$ (water, mmol g$^{-1}$ Pa$^{-1}$)"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
axs[0].set_ylabel("predicted log$_{10}$ K$_H$"); axs[0].legend(loc="upper left", frameon=False, fontsize=9)
fig.suptitle("AquaMOF: water Henry coefficient, 909 held-out CoRE MOFs", fontsize=12)
fig.tight_layout(); fig.savefig("runs/parity_plot.png", dpi=200); print("saved runs/parity_plot.png")
