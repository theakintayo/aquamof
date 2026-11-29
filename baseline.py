"""Tabular baselines for task 1 (log10 water KH) on the same train/test split as the GPT.
Usage: python baseline.py data/
Reports: predict-the-mean, trees on geometry only, trees on geometry + metal + simple linker-chemistry counts.
"""
import sys, json, numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
try:
    from xgboost import XGBRegressor
    make = lambda: XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8)
    NAME = "XGBoost"
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    make = lambda: HistGradientBoostingRegressor(max_iter=600, learning_rate=0.03, random_state=0)
    NAME = "HistGradientBoosting"

d = sys.argv[1] if len(sys.argv) > 1 else "data/"
tr, te = pd.read_csv(f"{d}/train.csv"), pd.read_csv(f"{d}/test.csv")
GEOM = ["LCD (Å)", "PLD (Å)", "Density (g/cm3)", "ASA (m2/g)", "VF", "PV (cm3/g)", "structure_dimension", "catenation"]
PATS = {"O": "O", "N": "N", "F": "F", "S": "S", "Cl": "Cl", "Br": "Br", "P": "P", "OH": r"O(?![-=\]])",
        "anion": r"\[O-\]", "carbox": r"C\(=O\)\[O-\]|C\(=O\)O", "arom_n": "n"}
METALS = ["Zn", "Cu", "Cd", "Co", "Mn", "Zr", "Ni", "La", "Eu", "Tb", "Al", "Fe", "Mg", "Ca", "Ag", "In", "Pb"]

def geom(x):
    return x[GEOM].copy()

def chem(x):
    X = geom(x); X["oms"] = (x["Has OMS"] == "Yes").astype(int)
    lk = x.text.str.extract(r"linker (.*?) \|")[0].fillna("")
    for k, p in PATS.items(): X["c_" + k] = lk.str.count(p)
    X["linker_len"] = lk.str.len()
    for m in METALS: X["m_" + m] = x["Metal Types"].astype(str).str.contains(m).astype(int)
    return X

EXTRA = ["wstab", "sstab", "tstab", "cp", "tpsa", "hbd", "hba"]
def chem_plus(x):
    X = chem(x)
    for c in EXTRA:
        if c in x: X[c] = pd.to_numeric(x[c], errors="coerce")
    return X

res = {"predict_mean": dict(mae=mean_absolute_error(te.log_kh, np.full(len(te), tr.log_kh.mean())), r2=0.0)}
for name, f in [("trees_geometry", geom), ("trees_geometry_chem", chem), ("trees_geometry_chem_stability", chem_plus)]:
    p = make().fit(f(tr), tr.log_kh).predict(f(te))
    res[name] = dict(mae=mean_absolute_error(te.log_kh, p), r2=r2_score(te.log_kh, p))
print(f"model: {NAME}")
for k, v in res.items(): print(f"{k:22s} MAE {v['mae']:.3f}  R2 {v['r2']:.3f}")
json.dump(res, open(f"{d}/baseline_metrics.json", "w"), indent=2)
