# AquaMOF — task 1 proof of concept

A small GPT, trained from scratch on MOFs written as text (the AlloyGPT approach), predicts each MOF's
**log10 water Henry coefficient (KH)** from its descriptors. Data: public CoRE MOF 2024 release (Zenodo 15055758).

## Data
- Computation-ready MOFs from the 12,089 recommended list that have public descriptors (the "SI" subset): 1,920
- After removing noisy labels (Widom relative error > 50 % or KH > 1,000 mmol/g/Pa): **1,399 MOFs**
- Split 80/10/10 (1,121 / 137 / 141) **by source structure**, so ASR/FSR versions of one MOF never straddle splits
- Label: `log10(H2O KH)` from `water.zip/widom.xlsx` (Widom insertion, 298 K, TIP4P water, PACMAN charges)
- The ~10k CSD-derived MOFs need a CSD licence + CSD Python API to obtain; adding them is the obvious next step

One record (one line):
```
<mof> metal Cu | oms yes | topo sql | dim 2 | cat 2 | lcd 8.86 | pld 5.79 | rho 0.579 | asa 5045 | vf 0.756 | pv 1.305 | linker Nc1cnccc1c1ccncc1 | logkh -5.29 </mof>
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
| linker | organic linker SMILES (from MOFid-v1) |
| logkh | label: log10 water KH (mmol/g/Pa) |

Raw CIF atomic coordinates are not included (future option).

## Model
- Character-level tokenizer; minimal GPT (4 layers, 128-dim, 0.9 M parameters) trained autoregressively on whole records
- Field order shuffled every time a record is seen (augmentation); extra loss weight on the label
- `--kh_bin 0.25`: the label is written as ONE token for its 0.25-wide bin; prediction = probability-weighted bin centre.
  This worked much better than generating the digits one character at a time.

## Results (test set, 141 MOFs; CPU runs)
| model | MAE (log units) | R² |
|---|---|---|
| predict the training mean | 1.03 | 0.00 |
| GPT, label as digit characters (2,000 steps) | 1.04 | −0.19 |
| **GPT, label as bin token (1,500 steps)** | **0.97** | **0.04** |
| gradient-boosted trees, geometry only | 0.94 | 0.01 |
| gradient-boosted trees, geometry + metal + linker-chemistry counts | **0.84** | **0.23** |

Honest reading: with 1.1k training MOFs the from-scratch GPT learns the record "language" but barely beats the mean on KH;
the tree model with chemistry features is the best so far. Geometry alone carries almost no signal for water affinity —
chemistry (open metal sites, polar groups on the linker) does. The bin-token GPT was still improving when stopped;
the GPU job trains a larger model for longer with 3 seeds.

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
2. Add the CSD-derived MOFs (needs CSD licence) — ~7x more data
3. Add chemistry fields the trees found useful, e.g. partial-charge statistics; optionally space group / cell parameters
4. Inverse design: put `logkh` first and generate the descriptors + linker
5. Fluoride layer: curated experimental uptake data and DFT binding energies
