# Licensing and attribution

This note clarifies what is and is not covered by this repository.

## Code and report

The experiment notebooks, build scripts, result tables, figures, and the report in this
repository were authored for **COMPX525 Deep Learning, Assignment 2** at the University of
Waikato. They are shared for the purpose of reproducing and reviewing the reported results.

## Dataset — not included

The **BirdCLEF 2026** dataset is **not** included in this repository. It is provided through
the Kaggle competition and is subject to that competition's rules and the licenses of the
underlying recordings (largely sourced from Xeno-canto and partner archives). You must
download it directly from Kaggle after accepting the competition rules; see
[`data/README.md`](data/README.md). Do not redistribute the dataset through this repository.

## Pretrained models and methods — used under their own licenses

The experiments depend on third-party models and libraries, each governed by its own license:

- **BirdNET** — pretrained audio embedding / classification model (and the `birdnetlib`
  wrapper). Used here only to extract embeddings and to filter generated audio.
- **AudioLDM 2** — text-to-audio latent diffusion model, accessed via Hugging Face
  `diffusers`. Used to generate candidate synthetic recordings.
- **EfficientNet** — ImageNet-pretrained backbone, accessed via `timm` / `torchvision`.
- Standard scientific Python libraries (NumPy, pandas, scikit-learn, librosa, etc.).

Refer to each project's repository for its license terms. No third-party model weights are
redistributed in this repository; they are downloaded at runtime from their official sources.
