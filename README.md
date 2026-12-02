# Attention-Based Protein Structure Prediction

Predict the 3D shape of a protein from its amino-acid sequence. This project trains a small attention model on [SidechainNet](https://github.com/jonathanking/sidechainnet) to predict 12 backbone and side-chain angles per residue, then rebuilds an all-atom structure and writes a side-by-side 3D view.

The model is a maintained, runnable version of [victor369basu/ProteinStructurePrediction](https://github.com/victor369basu/ProteinStructurePrediction) (MIT). It is not AlphaFold. It does not use multiple-sequence alignments. It is a compact sequence-to-angle network you can train on a laptop with the bundled debug dataset.

## What the model does

Each residue is turned into either:

- a 49-dimensional feature vector (one-hot sequence, position-specific scoring matrix, secondary structure, and information content), or
- an integer residue id (20 amino acids plus a padding token).

The network predicts sine and cosine for 12 angles so that angles near \(\pi\) and \(-\pi\) are treated as the same value. SidechainNet then converts those angles back into atomic coordinates.

## Setup

Use Python 3.11. ProDy, which SidechainNet needs, publishes a Windows wheel for 3.11 and does not publish one for 3.12 or 3.13.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first training run downloads about 65 MB of SidechainNet data into `sidechainnet_data/`. The default dataset is the small `debug` set. CASP 12 at 30% thinning is the larger set used for a real training run. OpenMM is installed from `requirements.txt` because current SidechainNet uses it to rebuild coordinates from angles.

## Train

PSSM features, one epoch, on the debug set:

```powershell
python main.py --train true --mode pssms --epoch 1 --batch 4 --casp_version debug
```

Integer sequence only:

```powershell
python main.py --train true --mode seqs --epoch 1 --batch 4 --casp_version debug
```

A full training run, matching the original experiment size:

```powershell
python main.py --train true --mode pssms --casp_version 12 --thinning 30 --epoch 10 --batch 4 --d_hidden 512 --dim 256 --d_embedding 32 --n_heads 8 --head_dim 64
```

Weights are saved to `models/model_weights.pth`. Loss curves are saved as `TrainingLoss.png` and `ValidationLoss.png`.

`--max_steps 1` stops after a single batch. Use it to confirm the training loop on a new machine.

## Predict and view a structure

```powershell
python main.py --train false --mode pssms --casp_version debug --idx 0
```

This writes:

- `plots/0_pred.pdb` — structure built from the predicted angles
- `plots/0_true.pdb` — structure built from the experimental angles
- `plots/0_compare.html` — open this file in a browser; the prediction is on top and the reference is below

Use the same `--mode` and model dimensions that were used for training.

## Check the model without downloading data

```powershell
python -m unittest tests.test_model
```

## Project layout

| File | Role |
| --- | --- |
| `main.py` | Loads data, trains, or writes structures |
| `model.py` | `ProteinNet` sequence-to-angle network |
| `attention_layer.py` | Multi-head attention block |
| `trainer.py` | Training loop and RMSE on held-out splits |
| `visualize.py` | Angle-to-coordinate build and HTML viewer |
| `config.py` | Command-line options |

## References

- SidechainNet: [jonathanking/sidechainnet](https://github.com/jonathanking/sidechainnet)
- Original implementation: [victor369basu/ProteinStructurePrediction](https://github.com/victor369basu/ProteinStructurePrediction)
- AlphaFold: Jumper et al., Nature 2021
- ProteinNet: AlQuraishi, BMC Bioinformatics 2019
