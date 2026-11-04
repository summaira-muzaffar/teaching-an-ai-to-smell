# Teaching an AI to Smell - Build Guide

For Summaira. Built from the article "Teaching an AI to smell: how it works and how to build it" (Hari), checked against the live OpenPOM repo on 4 Nov 2026.

## What you are building

Two separate models. Do not mix them up:

1. **The molecule model (do this first, free).** SMILES string in, 138 smell-word scores out. This is OpenPOM / the Principal Odor Map: an MPNN graph network, 5 message-passing rounds, a 256-number odor-map embedding, trained on 4,983 labelled molecules.
2. **The sensor model (optional, about $20 plus a Pi).** A Bosch BME688 chip sniffs real air and a small classifier names smells you recorded yourself. It does not use OpenPOM, cannot name a smell it was never trained on, and calls anything new the closest smell it knows.

## The one honest change from the article

The article's install route no longer works as written on current Colab. OpenPOM pins Python 3.10, PyTorch 2.4.0, a DeepChem pre-release, and DGL wheels built for torch 2.4. Current Colab ships newer versions, so the original notebook fails at install, before any training.

Your notebook keeps everything that matters (same dataset file, same 138 labels, same model shape and hyperparameters, same ROC-AUC metric) and reimplements the model in plain PyTorch + RDKit, which install cleanly today. The original OpenPOM route is in the notebook appendix, commented out, with its two traps named:

- Its pretrained ensemble checkpoints in Git are Git LFS pointers (133 bytes each), not real weights. You need `git lfs pull` to get the real 25 MB files.
- There is no single ready trained model served as a normal download.

## Run order (model half)

1. Open `OpenPOM_AI_Smell_Training_and_Prediction.ipynb` in Google Colab.
2. **Start from a fresh runtime.** Runtime, Change runtime type, T4 GPU.
3. Run every cell top to bottom, once.
4. **First cell must print:** `>>> AI-SMELL v1.0 MODERN MPNN <<<`. If that line is missing, you have the wrong file open. Stop and reopen this one.
5. First run is `EPOCHS = 5` (already set). Then set `EPOCHS = 30` in the training cell and re-run training, evaluation and prediction cells only.

## What a good result looks like

- ROC-AUC: 0.5 is guessing. After 5 epochs, expect roughly 0.65 to 0.80 on the full run. The paper's 10-model ensemble, trained much longer, reports about 0.89. Do not expect 0.89 from the starter run.
- Prediction check: vanillin (`COc1cc(C=O)ccc1O`) should push vanilla and sweet up. Isoamyl acetate (`CC(C)CCOC(C)=O`) should push banana and fruity up. Ethanol (`CCO`) gives a flat, weak chart, that is normal.
- Odor map check: vanillin's nearest neighbours should start looking sweet, floral, vanilla-like as training improves. After a 5-epoch run they will still be rough.

## Testing done before this reached you

Every code cell was compile-checked, and the CPU-testable parts were run locally on the real dataset before delivery: featurizer on real molecules (ethanol = 3 atoms, vanillin = 11), the batch collate on real rows, a full model forward and backward pass (logits 8 x 138, POM 8 x 256), one real training epoch on a subset with checkpoint saving, the ROC-AUC evaluation, `predict_smiles`, the odor-map neighbour search, and the sensor classifier template. All passed. One real bug was caught and fixed by this test (the first prediction function crashed on new molecules outside the dataset).

**Not tested:** the actual GPU run in your Colab account. That is the one step only you can do, and it is step 2 above.

## Sensor half checklist (BME688)

Buy / prepare:
- [ ] Adafruit BME688 breakout board, about $19.95
- [ ] Raspberry Pi + microSD + a sealed container for samples
- [ ] A Windows PC (Bosch BME AI-Studio is Windows only)

Do:
- [ ] Run a new board for a day or two first (burn-in), then warm it up about 30 minutes before each recording session.
- [ ] Record each smell several times. Coffee and plain air are good first classes.
- [ ] Record on **different days**, not all in one sitting. Same-day-only testing fakes a perfect score because humidity and sensor drift have not changed.
- [ ] In BME AI-Studio: one class per smell, train, read the confusion matrix.
- [ ] Deploy to the board only above 80% held-out accuracy. Above 90% is good. 100% usually means too little data.
- [ ] The notebook's last code cell is a Python version of this same workflow. Practise on its demo data now, then swap in a CSV of your real recordings (feature columns plus a `label` column).

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| No GPU, training slow | Runtime is CPU | Change runtime type to T4 GPU, restart, run all |
| Checkpoint file is 133 bytes (legacy route) | Git LFS pointer, not weights | `git lfs pull` in the cloned repo |
| RDKit cannot parse a SMILES | Bad or non-standard string | Check the string on PubChem for that exact molecule |
| Test ROC-AUC near 0.5 after 5 epochs on a tiny subset | Undertrained, expected | Run the full data, raise epochs to 30 |
| Sensor says 100% accuracy | Train and test from the same sitting | Record a fresh test set on another day |
| Sensor names a new smell wrong | By design, it only knows its trained classes | Add that smell as a class and retrain |

## Next steps after the first good run

1. Ensemble: train the same notebook 3 to 10 times (change the seed in the split cell), average the prediction scores. That is how the paper gets to about 0.89.
2. Try your own molecules: search an ingredient name plus the word SMILES on PubChem.
3. Decide only then whether the BME688 hardware half is worth buying.
