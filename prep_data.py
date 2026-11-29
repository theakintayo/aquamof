"""AquaMOF task 1: build text records for predicting log10(water KH) for ALL computation-ready CoRE MOF 2024 entries.

Data sources (no CSD licence needed - these are properties, not crystal structures):
  - CR.json  : properties of every computation-ready MOF (SI + CSD-derived), from the CoRE MOF Tools repo
  - rec.csv  : the 12,089 recommended unique computation-ready MOFs (Zenodo 15055758)
Usage: python prep_data.py <raw_dir> <out_dir>      (run ./download_data.sh first)
"""
import sys, os, re, json, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog("rdApp.*")
from sklearn.model_selection import GroupShuffleSplit

raw, out = sys.argv[1], sys.argv[2]
cr = json.load(open(f"{raw}/CR.json"))
rec = set(pd.read_csv(f"{raw}/rec.csv")["core-mof-id"].str.strip())

rows = []
for subset in ["ASR", "FSR", "Ion"]:
    for cid, v in cr[subset].items():
        w = v.get("Widom")
        if cid not in rec or not isinstance(w, list) or not all(isinstance(x, (int, float)) for x in w[:2]):
            continue                     # skips 4 malformed KH entries in CR.json
        topo = v.get("Topology") or {}
        rows.append(dict(
            coreid=cid, refcode=v["refcode"], source=v.get("Source"),
            metal=v.get("Metal"), oms=str(v.get("hasOMS", "unk")).lower(),
            topo=topo.get("AllNode"), dim=v.get("Dimension"), cat=topo.get("Catenation"),
            lcd=v.get("LCD"), pld=v.get("PLD"), rho=v.get("Density"), asa=v.get("GSA"),   # GSA = m2/g
            vf=v.get("VF"), pv=v.get("GPV"),                                                # GPV = cm3/g
            sg=(v.get("SpaceGroup") or {}).get("number"),
            # ML-predicted stabilities from the database (NOT derived from water adsorption -> no label leakage).
            # Deliberately NOT used: WaterClass and GEMC, which come from the same water-adsorption simulations as KH.
            wstab=(v.get("Stability") or {}).get("Water"), sstab=(v.get("Stability") or {}).get("Solvent"),
            tstab=(v.get("Stability") or {}).get("Thermal"), cp=(v.get("HeatCapacity") or {}).get("300K"),
            mofid=str((v.get("mofid") or {}).get("v1", "")),
            kh=v["Widom"][0], kh_err=v["Widom"][1]))
df = pd.DataFrame(rows)
n0 = len(df)

# --- label cleaning: keep confident, physically sensible values ---
df = df[(df.kh > 1e-12) & (df.kh_err / df.kh < 0.5) & (df.kh <= 1e3)].copy()
df["log_kh"] = np.log10(df.kh)
print(f"recommended MOFs with KH: {n0} -> kept {len(df)} after label cleaning  {df.source.value_counts().to_dict()}")

# group = original source structure, so ASR/FSR/ion versions of one MOF stay in the same split
df["group"] = df.refcode.str.replace(r"_(ASR|FSR|ion)_pacman$", "", regex=True)

def linker(m):
    if "MOFid" not in m:
        return "unknown"
    smi = m.split(" ")[0]
    parts = [p for p in smi.split(".") if not re.fullmatch(r"\[[A-Z][a-z]?\]", p)]  # drop bare metal atoms
    return ".".join(parts) if parts else "unknown"

def linker_chem(m):
    """Polarity descriptors of the linker(s) from RDKit: polar surface area per atom, H-bond donors/acceptors."""
    smi = linker(m)
    mol = Chem.MolFromSmiles(smi, sanitize=False) if smi != "unknown" else None
    if mol is None:
        return dict(tpsa=None, hbd=None, hba=None)
    try:
        mol.UpdatePropertyCache(strict=False); Chem.GetSymmSSSR(mol)
        return dict(tpsa=rdMolDescriptors.CalcTPSA(mol) / max(mol.GetNumAtoms(), 1),
                    hbd=rdMolDescriptors.CalcNumHBD(mol), hba=rdMolDescriptors.CalcNumHBA(mol))
    except Exception:
        return dict(tpsa=None, hbd=None, hba=None)

def fmt(x, f):
    try:
        return format(float(x), f)
    except (TypeError, ValueError):
        return "unk"

def topo_s(t):
    return t if isinstance(t, str) and t not in ("unknown", "unnamed", "unstable", "nan") else "unk"

def record(r):
    fields = [
        f"metal {r.metal}",
        f"oms {r.oms}",
        f"topo {topo_s(r.topo)}",
        f"dim {fmt(r.dim, '.0f')}",
        f"cat {fmt(r["cat"], '.0f')}",
        f"lcd {fmt(r.lcd, '.2f')}",
        f"pld {fmt(r.pld, '.2f')}",
        f"rho {fmt(r.rho, '.3f')}",
        f"asa {fmt(r.asa, '.0f')}",
        f"vf {fmt(r.vf, '.3f')}",
        f"pv {fmt(r.pv, '.3f')}",
        f"wstab {fmt(r.wstab, '.2f')}",
        f"sstab {fmt(r.sstab, '.2f')}",
        f"tstab {fmt(r.tstab, '.0f')}",
        f"cp {fmt(r.cp, '.3f')}",
        f"linker {linker(r.mofid)}",
        f"tpsa {fmt(r.tpsa, '.2f')}",
        f"hba {fmt(r.hba, '.0f')}",
        f"hbd {fmt(r.hbd, '.0f')}",
    ]
    return "<mof> " + " | ".join(fields) + f" | logkh {r.log_kh:+.2f} </mof>"

df = df.join(pd.DataFrame([linker_chem(m) for m in df.mofid], index=df.index))
df["text"] = df.apply(record, axis=1)

# 80/10/10 split by group
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
tr, rest = next(gss.split(df, groups=df.group))
dtr, drest = df.iloc[tr], df.iloc[rest]
va, te = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=0).split(drest, groups=drest.group))
splits = {"train": dtr, "val": drest.iloc[va], "test": drest.iloc[te]}

# column names kept compatible with baseline.py
ren = {"lcd": "LCD (Å)", "pld": "PLD (Å)", "rho": "Density (g/cm3)", "asa": "ASA (m2/g)", "vf": "VF",
       "pv": "PV (cm3/g)", "dim": "structure_dimension", "cat": "catenation", "metal": "Metal Types"}
os.makedirs(out, exist_ok=True)
for k, d in splits.items():
    d = d.rename(columns=ren).assign(**{"Has OMS": d.oms.str.capitalize()})
    d[["coreid", "group", "source", "log_kh", "text", *ren.values(), "Has OMS",
       "wstab", "sstab", "tstab", "cp", "tpsa", "hbd", "hba"]].to_csv(f"{out}/{k}.csv", index=False)
    with open(f"{out}/{k}.txt", "w") as f:
        f.write("\n".join(d.text) + "\n")
    print(k, len(d), "records")
print("\nexample:\n" + df.text.iloc[-1])
print("log_kh:", df.log_kh.describe().round(2).to_dict())
print("record length (chars): max", df.text.str.len().max(), " median", int(df.text.str.len().median()))
