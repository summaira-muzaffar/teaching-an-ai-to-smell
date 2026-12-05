# Teaching an AI to Smell
Live demo: https://huggingface.co/spaces/summaira-muzaffar/openpom-odor-predictor

Predicting what a molecule smells like, straight from its structure.

A reproduction and extension of the Principal Odor Map (POM) from Lee et al. (Science, 2023), using the OpenPOM dataset: 4,983 molecules, each labelled with up to 138 odor descriptors (fruity, smoky, vanilla, fishy and 134 more).

## What I did

- Reimplemented the POM model as a message passing neural network (MPNN) in plain PyTorch and RDKit: SMILES in, atom graph, 5 rounds of message passing, a 256 dimensional odor map embedding, then 138 odor scores out. I rebuilt it without DeepChem and DGL because the original OpenPOM environment (Python 3.10, PyTorch 2.4, DGL wheels for torch 2.4) no longer installs on current Colab.
- Trained and honestly evaluated it on a held out test set (80/10/10 split, seed 42): test ROC-AUC 0.672 after 5 epochs on a free T4 GPU.
- Added a Morgan fingerprint MLP baseline on the same split, so the graph model is compared against a simpler method.
- Diagnosed flat, overconfident predictions in my first run (rare label loss weights up to 64x inflating every score) and fixed it by capping the class weights at 10x, then retrained for 30 epochs.
- Ran ablations (message passing steps 5 vs 3, class weighting on vs off) and analysed ROC-AUC by smell family, with case studies of the best and worst test predictions.

## Results

All on the same split (seed 42), test ROC-AUC, macro over 137 scorable labels. Full details in RESULTS_SUMMARY.md.

| Model | Test ROC-AUC |
|---|---|
| MPNN (POM reproduction), 5 epochs, uncapped weights | 0.672 |
| MPNN improved, capped weights, 30 epochs | 0.811 |
| Morgan fingerprint MLP baseline, 25 epochs | 0.850 |

The simple fingerprint baseline beat the graph model on this 4,983 molecule dataset. That is reported here on purpose: at this dataset size, substructure fingerprints are hard to beat, and the graph model's own ablations show its class weighting, not its size, doing most of the work (no weighting: 0.502, chance level; 3 message passing steps: 0.674).

Best smell family: off and pungent (0.896). Weakest: green and herbal (0.699).

## Files in this repo

- `OpenPOM_AI_Smell_Training_and_Prediction.ipynb` - v1 reproduction notebook (the 0.672 run).
- `AI_Smell_Improvements.ipynb` - baseline, weighting fix, ablations, family analysis, odor map figure, live demo, and the results summary writer.
- `curated_GS_LF_merged_4983.csv` - the OpenPOM dataset (see credit below).
- `RESULTS_SUMMARY.md` - the verified numbers from the improvements run.
- `AI_Smell_Build_Guide.md` - run order, expected results and troubleshooting.

## How to run

Open either notebook in Google Colab, select a T4 GPU runtime, and run all cells top to bottom. The dataset is in this repo and the notebooks also download it automatically.

## Credit and limits

Dataset and original model: OpenPOM by Barsainyan et al., reproducing Lee et al., "A principal odor map unifies diverse tasks in olfactory perception", Science 2023. Data sources: GoodScents and Leffingwell. My contribution is the reimplementation, baseline, weighting fix, ablations and analysis. Limits: single molecules only, no mixtures, no odor intensity, and catalogue labels are noisy.

Author: Summaira Muzaffar, BS Computer Science, Research Assistant at CARE (dotAI).
