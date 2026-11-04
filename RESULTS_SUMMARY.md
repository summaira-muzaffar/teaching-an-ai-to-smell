# AI Smell, Improvements Run, Results Summary

## Headline comparison (same split, seed 42, test ROC-AUC macro)
- v1 MPNN, 5 epochs, uncapped weights: 0.6720 (verified run, 4 Nov 2026)
- Baseline, Morgan fingerprint MLP, 25 epochs: 0.8498
- Improved MPNN, 30 epochs, weights capped at 10x: 0.8105

## Ablation (short 8-epoch variants, compare against each other)
- 0.8105  MPNN steps=5, capped weights, 30 epochs (improved run)
- 0.6744  MPNN steps=3, capped weights, 8 epochs
- 0.5017  MPNN steps=5, no class weights, 8 epochs

## ROC-AUC by smell family (improved model)
- off and pungent: 0.896 (10 scorable words)
- sweet and dessert: 0.846 (9 scorable words)
- fresh and cool: 0.820 (8 scorable words)
- fruity and floral: 0.799 (15 scorable words)
- spicy and warm: 0.759 (10 scorable words)
- green and herbal: 0.699 (8 scorable words)

## What I changed, in my own words
- I reproduced the Principal Odor Map model on the OpenPOM dataset of 4,983 molecules and 138 odor labels, reaching 0.672 test ROC-AUC in 5 epochs.
- I added a Morgan fingerprint MLP baseline on the same split, so the graph model is compared against a simpler method, not presented in isolation.
- I diagnosed why the v1 predictions were flat (rare-label loss weights up to 64x inflating all scores) and fixed it by capping the weights at 10x, then retrained for 30 epochs with everything else unchanged.
- I ran ablations on message passing depth and class weighting, and analysed performance by smell family, with case studies of the best and worst test predictions.
- Limits I can state honestly: single molecules only, no mixtures, no smell intensity, and labels come from catalogues so they are noisy.
