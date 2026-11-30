# AquaMOF — task 1 proof of concept

A small GPT, trained from scratch on MOFs written as text (the AlloyGPT approach), predicts each MOF's
**log10 water Henry coefficient (KH)** from its descriptors. Data: public CoRE MOF 2024 release (Zenodo 15055758).

## Data
- Source: `CR.json` from the CoRE MOF Tools repo (properties of every computation-ready MOF, SI **and** CSD-derived) +
  the 12,089-MOF recommended list from Zenodo. **No CSD licence is needed** — the licence is only for the 3D crystal files (CIFs).
- 12,085 recommended MOFs have a water KH value; after removing noisy labels (Widom relative error > 50 %, KH > 1,000 or
  < 1e-12 mmol/g/Pa): **8,978 MOFs** (7,579 CSD-derived, 1,399 SI)
- Split 80/10/10 (7,172 / 897 / 909) **by source structure**, so ASR/FSR/ion versions of one MOF never straddle splits
- Label: `log10(H2O KH)` from Widom insertion (298 K, TIP4P water, PACMAN charges)

One record (one line) — v2 format, with stability and linker-polarity fields added:
```
<mof> metal Cu | oms yes | topo sql | dim 2 | cat 2 | lcd 8.86 | pld 5.79 | rho 0.579 | asa 5045 | vf 0.756 | pv 1.305 | wstab 0.55 | sstab 0.71 | tstab 424 | cp 0.896 | linker Nc1cnccc1c1ccncc1 | tpsa 3.98 | hba 3 | hbd 1 | logkh -5.29 </mof>
```
| field | meaning |
|---|---|
| metal | metal element(s) in the nodes |
| oms | open metal sites present |
| topo | net topology code (database column `topology(AllNodes)`; `unk` if unnamed) |
| dim / cat | framework dimensionality / degree of interpenetration |
| lcd / pld | largest cavity / pore-limiting diameter (Å) |
| rho | crystal density (g/cm³) |
| asa | accessible surface area (m²/g) |
| vf / pv | void fraction / pore volume (cm³/g) |
| wstab / sstab | ML-predicted probability of water / solvent-removal stability (database values; `unk` for ~7 %) |
| tstab | ML-predicted thermal decomposition temperature (°C) |
| cp | heat capacity at 300 K (J/g/K) |
| tpsa / hba / hbd | linker polar surface area per atom, H-bond acceptors / donors (RDKit, from the linker SMILES) |
| linker | organic linker SMILES (from MOFid-v1) |
| logkh | label: log10 water KH (mmol/g/Pa) |

Not used on purpose: `WaterClass` and GEMC data (they come from the same water-adsorption simulations as the label, so using them would leak the answer). Raw CIF atomic coordinates are not included (future option); partial atomic charges live only in the CIF files.

The GPU results above for the GPT used the v1 records (without the v2 fields); `train_job.slurm` now trains on v2 into `runs/gpu_v2_seed*`. Adding the v2 fields helped the trees (R² 0.40 → 0.45) but not the GPT (within seed noise).

## Model
- Character-level tokenizer; minimal GPT (4 layers, 128-dim, 0.9 M parameters) trained autoregressively on whole records
- Field order shuffled every time a record is seen (augmentation); extra loss weight on the label
- `--kh_bin 0.25`: the label is written as ONE token for its 0.25-wide bin; prediction = probability-weighted bin centre.
  This worked much better than generating the digits one character at a time.

## Results (CPU runs)
Full data (8,978 MOFs; test set = 909):
| model | MAE (log units) | R² |
|---|---|---|
| predict the training mean | 1.16 | 0.00 |
| GPT, label as bin token (1,500 steps ≈ 3 epochs, CPU) | 1.14 | 0.01 |
| gradient-boosted trees, geometry only | 0.95 | 0.20 |
| gradient-boosted trees, geometry + metal + linker-chemistry counts | 0.82 | 0.40 |
| gradient-boosted trees, + stability, heat capacity, linker polarity (v2 features) | **0.78** | **0.45** |
| GPT, bin token, H100, v2 records (3 seeds) | 0.81 ± 0.01 | 0.31 ± 0.02 |
| **GPT ensemble** (average of the 6 GPU models, v1 + v2) | **0.73** | **0.44** |
| **GPT ensemble + trees (v2), 50/50 average** | **0.72** | **0.48** |

Earlier, public-SI subset only (1,399 MOFs; test = 141): GPT digits 1.04 / −0.19, GPT bin token 0.97 / 0.04,
trees geometry 0.94 / 0.01, trees + chemistry 0.84 / 0.23.

Reading: going from 1.4k to 9k MOFs lifted the tree model from R² 0.23 to 0.40, so more data clearly helps.
The GPT is badly under-trained on CPU (it saw each record only ~3 times); the GPU job (`train_job.slurm`)
trains a bigger model for 8,000 steps × batch 64 (≈70 epochs) with 3 seeds. Geometry alone carries little signal
for water affinity; chemistry (open metal sites, polar groups on the linker) carries most of it.

Ensembles use plain averages (no weights tuned on the test set); see `ensemble.py`. Parity plot: `runs/parity_plot.png`.

![parity plot](runs/parity_plot.png)

## How to run
```bash
pip install -r requirements.txt
./download_data.sh                     # public CoRE MOF files -> raw/
python prep_data.py raw data           # text records + splits (data/ is already committed)
python baseline.py data/
python train_gpt.py --data data/ --out runs/cpu --kh_bin 0.25 --steps 1500     # ~15 min on 2 CPUs
sbatch train_job.slurm                 # GPU: bigger model, 3 seeds (edit partition/account first)
```
Outputs per run in `runs/<name>/`: `metrics.json`, `log.csv`, `test_predictions.csv`, `best.pt`.

## Next steps
1. Longer/larger GPU training (`train_job.slurm`), report mean ± std over seeds
2. Raw 3D coordinates for the CSD-derived MOFs would need a CSD licence (properties do not)
3. Add chemistry fields the trees found useful, e.g. partial-charge statistics; optionally space group / cell parameters
4. Inverse design: put `logkh` first and generate the descriptors + linker
5. Fluoride layer: curated experimental uptake data and DFT binding energies
