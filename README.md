<div align="center">

<h1>Teaching an AI to Smell</h1>

**Predicting what a molecule smells like, straight from its structure.**

[Live Demo](https://huggingface.co/spaces/summaira-muzaffar/openpom-odor-predictor) · [What it does](#what-it-does) · [How it works](#how-it-works) · [What I did](#what-i-did) · [Results](#results)

</div>

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![RDKit](https://img.shields.io/badge/RDKit-1E6F5C)](https://www.rdkit.org/) [![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face-FFD21F?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/summaira-muzaffar/openpom-odor-predictor)

Live demo: https://huggingface.co/spaces/summaira-muzaffar/openpom-odor-predictor

## What it does

Predicting what a molecule smells like, straight from its structure.

- Give the model a molecule, written as a SMILES string.
- SMILES is a short text code for a molecule's structure.
- The model predicts which of 138 smell words apply, such as fruity, smoky, vanilla, fishy.
- It is a reproduction and extension of the Principal Odor Map (POM) from Lee et al. (Science, 2023).
- It uses the OpenPOM dataset: 4,983 molecules, each labelled with up to 138 odor descriptors.

## How it works

![Architecture](architecture.svg)

- Give the model a molecule, written as a SMILES string, which is a short text code for a molecule.
- RDKit turns that text into an atom graph, where atoms are nodes and bonds are edges.
- The MPNN passes information between atoms for 5 rounds, then maps it to a 256 number odor map.
- That odor map is used to predict which of 138 smell words apply, such as fruity or smoky.
- A Morgan fingerprint MLP baseline is trained on the same split, so the graph model can be compared.
- The improved MPNN scored 0.811 and the baseline scored 0.850, on the test set ROC-AUC.

## What I did

- Reimplemented the POM model as a message passing neural network (MPNN) in plain PyTorch and RDKit.
- An MPNN is a model that passes information between the atoms of a molecule, along its bonds.
- Steps: SMILES in, atom graph, 5 rounds of message passing, a 256 dimensional odor map embedding, then 138 odor scores out.
- I rebuilt it without DeepChem and DGL, because the original OpenPOM environment (Python 3.10, PyTorch 2.4, DGL wheels for torch 2.4) no longer installs on current Colab.
- Trained and honestly evaluated it on a held out test set (80/10/10 split, seed 42).
- Added a Morgan fingerprint MLP baseline on the same split, so the graph model is compared against a simpler method.
- A Morgan fingerprint is a list of the small substructures inside a molecule.
- An MLP is a simple neural network with fully connected layers.
- Diagnosed flat, overconfident predictions in my first run: rare label loss weights up to 64x were inflating every score.
- Fixed it by capping the class weights at 10x, then retrained for 30 epochs.
- Ran ablations and analysed ROC-AUC by smell family, with case studies of the best and worst test predictions.
- An ablation is a test where one part is removed or changed, to see what it was doing.

## Results

All on the same split (seed 42). Test ROC-AUC, macro average over 137 scorable labels. ROC-AUC measures how well the model ranks true smells above false ones, 1.0 is perfect, 0.5 is chance. Full details in RESULTS_SUMMARY.md.

| Model | Test ROC-AUC |
|---|---|
| MPNN (POM reproduction), 5 epochs, uncapped weights | 0.672 |
| MPNN improved, capped weights, 30 epochs | 0.811 |
| Morgan fingerprint MLP baseline, 25 epochs | 0.850 |

What the table says, in plain words:

- The simple fingerprint baseline beat the graph model on this 4,983 molecule dataset.
- That is reported here on purpose.
- At this dataset size, substructure fingerprints are hard to beat.
- The graph model's own ablations show its class weighting, not its size, doing most of the work.
- No weighting: 0.502, chance level.
- 3 message passing steps: 0.674.

By smell family:

- Best smell family: off and pungent, 0.896.
- Weakest: green and herbal, 0.699.

## How to run it

Open either notebook in Google Colab, select a T4 GPU runtime, and run all cells top to bottom.

- The dataset is in this repo.
- The notebooks also download it automatically.

## Files in this repo

| File | Job |
|---|---|
| `OpenPOM_AI_Smell_Training_and_Prediction.ipynb` | v1 reproduction notebook (the 0.672 run) |
| `AI_Smell_Improvements.ipynb` | Baseline, weighting fix, ablations, family analysis, odor map figure, live demo, and the results summary writer |
| `curated_GS_LF_merged_4983.csv` | The OpenPOM dataset (see credit below) |
| `RESULTS_SUMMARY.md` | The verified numbers from the improvements run |
| `AI_Smell_Build_Guide.md` | Run order, expected results and troubleshooting |

## Credit and limits

- Dataset and original model: OpenPOM by Barsainyan et al., reproducing Lee et al., "A principal odor map unifies diverse tasks in olfactory perception", Science 2023.
- Data sources: GoodScents and Leffingwell.
- My contribution is the reimplementation, baseline, weighting fix, ablations and analysis.
- Limits: single molecules only, no mixtures, no odor intensity, and catalogue labels are noisy.

Author: Summaira Muzaffar, BS Computer Science, Research Assistant at CARE (dotAI).
