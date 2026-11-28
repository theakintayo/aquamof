"""AquaMOF task 1: build text records for predicting log10(water KH) from CoRE MOF 2024 (SI subset).
Usage: python prep_data.py <data_dir> <out_dir>
data_dir needs: ASR/FSR/ION_data_SI_20250204.csv, 12089-recommended-screening-list.csv (as rec.csv), water/widom.xlsx
"""
import sys, re, json, numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit

data, out = sys.argv[1], sys.argv[2]
desc = pd.concat([pd.read_csv(f"{data}/{s}_data_SI_20250204.csv") for s in ["ASR", "FSR", "ION"]])
rec = set(pd.read_csv(f"{data}/rec.csv")["core-mof-id"].str.strip())
kh = pd.concat(pd.read_excel(f"{data}/water/widom.xlsx", sheet_name=None).values())
kh.columns = ["coreid", "kh", "kh_err"]

df = desc[desc.coreid.isin(rec)].merge(kh, on="coreid")
n0 = len(df)
# --- label cleaning: keep confident, physically sensible values ---
df = df[(df.kh > 0) & (df.kh_err / df.kh < 0.5) & (df.kh <= 1e3)]
df["log_kh"] = np.log10(df.kh)
print(f"merged {n0} -> kept {len(df)} after label cleaning")

# group = original source structure, so ASR/FSR versions of one MOF stay in the same split
df["group"] = df.refcode.str.replace(r"_(ASR|FSR|ion)_pacman$", "", regex=True)

def linker(row):
    m = str(row["mofid-v1"]).split(" ")[0]          # SMILES part of MOFid-v1
    parts = [p for p in m.split(".") if not re.fullmatch(r"\[[A-Z][a-z]?\]", p)]  # drop bare metal atoms
    return ".".join(parts) if parts else "unknown"

def topo(row):
    t = str(row["topology(AllNodes)"])
    return t if t not in ("nan", "unnamed") else "unk"

def record(r, with_label=True):
    fields = [
        f"metal {r['Metal Types']}",
        f"oms {r['Has OMS'].lower()}",
        f"topo {topo(r)}",
        f"dim {int(r['structure_dimension'])}",
        f"cat {int(r['catenation'])}" if pd.notna(r['catenation']) else "cat unk",
        f"lcd {r['LCD (Å)']:.2f}",
        f"pld {r['PLD (Å)']:.2f}",
        f"rho {r['Density (g/cm3)']:.3f}",
        f"asa {r['ASA (m2/g)']:.0f}",
        f"vf {r['VF']:.3f}",
        f"pv {r['PV (cm3/g)']:.3f}",
        f"linker {linker(r)}",
    ]
    s = "<mof> " + " | ".join(fields) + " | logkh "
    return s + (f"{r['log_kh']:+.2f} </mof>" if with_label else "")

df["text"] = df.apply(record, axis=1)

# 80/10/10 split by group
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
tr, rest = next(gss.split(df, groups=df.group))
dtr, drest = df.iloc[tr], df.iloc[rest]
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=0)
va, te = next(gss2.split(drest, groups=drest.group))
splits = {"train": dtr, "val": drest.iloc[va], "test": drest.iloc[te]}

import os; os.makedirs(out, exist_ok=True)
cols = ["coreid", "group", "log_kh", "text", "LCD (Å)", "PLD (Å)", "Density (g/cm3)", "ASA (m2/g)", "VF",
        "PV (cm3/g)", "structure_dimension", "catenation", "Metal Types", "Has OMS"]
for k, d in splits.items():
    d[cols].to_csv(f"{out}/{k}.csv", index=False)
    with open(f"{out}/{k}.txt", "w") as f:
        f.write("\n".join(d.text) + "\n")
    print(k, len(d), "records")
print("\nexample:\n" + df.text.iloc[0])
print("\nlog_kh stats:", df.log_kh.describe().round(2).to_dict())
print("max record length (chars):", df.text.str.len().max(), " median:", int(df.text.str.len().median()))
