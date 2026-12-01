# Notes: ideas to make this novel

## Dropped (29 Nov)
- **Functional maps between latent spaces**: already published as Latent Functional Maps (Fumero et al., NeurIPS 2024, arXiv 2406.14183), including the CKA comparison.
- **Tonnetz GNN on chroma**: the Tonnetz is a circulant graph on 12 nodes, so a weight-shared GNN on it is a Z12 convolution with a small filter. Harmony is also our weakest group (0.303 alone, no gain on top of timbre).
- **"A Tonnetz model gives a structured latent action"**: true by construction, so not a finding.
- **Pitch shift as a group action on AST, using `librosa.effects.pitch_shift`**: the pilot is invalid. Shifting +1 then -1 semitone (musically no change) moved the embedding more than a single shift and cut validation accuracy from 0.736 to 0.416. The maps learn vocoder artefacts, not pitch.

## Pilot results (single 10 s window, 442 train / 197 valid clips, throwaway code)
- Chroma control behaves as theory says: maps compose, octave returns, eigenvalues of the one-semitone map sit at multiples of 30 degrees.
- AST: no octave structure (shifts 12 apart are further apart than shifts 10 apart), and the sum of two shifts never ranked first among the fitted maps.
- What changes predictions (LDA + kNN, share of 197 validation clips):
  - vocoder +1 then -1 semitone: 53%
  - resampling speed change of 1 semitone: 15%
  - gain -6 dB: 14% (accuracy 0.736 to 0.670)
  - MP3 128k or 64k: 11%, accuracy unchanged
  - white noise at 40 dB SNR: 3%
- Loudness does not explain the drop on outside clips: with every clip set to the same RMS, test 0.859 and outside 0.579 (was 0.855 and 0.568).
- MP3 does not explain it either (accuracy unchanged above).

## Still open
- **Speed change as a clean one-parameter group.** Plain resampling has no vocoder, and two speed changes compose exactly in audio. Test: do the fitted maps compose, across several encoders? Closest work: Kanatas et al. 2026 (arXiv 2608.14819) measure transposition equivariance in music models but fit no maps and test no composition; Grasse and Tata 2026 (arXiv 2602.18635) find no chroma equivalence in AST on isolated notes. Needs at least three encoders for a paper.
- **Why the outside drop?** Codec and loudness are ruled out. Next suspects: genre tags mean something different in FMA, and artist or era differences. Needs more outside clips with checked labels.
- **Gain sensitivity.** Halving the volume changes 14% of predictions. Gain only adds a constant to the log-mel input, so normalising each clip removes it exactly. Normalised features lost 3.6 points on validation but none on test, so no clear gain yet.

## Remember
- Check course rules on publishing / reuse before sharing anything.
- Use the fault-filtered split throughout; seeds ≥ 3; test once.
- Current numbers (test): AST + LDA + kNN 0.855, AST + kNN 0.803; handcrafted: SVM 0.624, LogReg 0.610, LDA + kNN 0.586, kNN 0.510. Outside clips: 0.568.
- AST was trained on AudioSet, whose labels include genres and whose YouTube clips may contain GTZAN songs: say so in the write-up.
- CLAP (`laion/larger_clap_music`) gives collapsed embeddings under transformers 5.22 (zero-shot 15%); not used.
