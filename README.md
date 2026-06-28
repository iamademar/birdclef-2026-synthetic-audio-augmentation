# Bioacoustic Generative Augmentation

> **Can generative AI fix the long tail of a 234-class bioacoustic classifier?**
> A controlled 2×2 study on Kaggle **BirdCLEF-2026**: frozen audio embeddings vs. a fine-tuned
> CNN, each trained with and without **AudioLDM 2** synthetic audio. Best model reaches
> **0.955 macro-AUC**, and the gains from synthetic data land where they matter most — the
> rare, data-poor species in the tail.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow_Lite-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Hugging Face Diffusers](https://img.shields.io/badge/🤗_Diffusers-FFD21E)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-BirdCLEF_2026-20BEFF?logo=kaggle&logoColor=white)

---

## TL;DR

Passive acoustic monitoring records hundreds of hours of wildlife audio, but the species
distribution is brutally long-tailed — many of the 234 target classes in BirdCLEF-2026 have
only a handful of recordings. This project asks whether **generative AI can manufacture the
training data the tail is missing.** I run a clean **2×2 ablation** — *frozen BirdNET
embeddings* vs. an *end-to-end fine-tuned EfficientNet*, each trained on the *original data*
vs. data *augmented with AudioLDM 2 synthetic audio* (filtered through BirdNET so only clips
recognisable as the intended species are kept). Synthetic augmentation gives a **modest but
real lift**, strongest for the fine-tuned model (**0.955 macro-AUC**, the best cell). The
honest caveat — front and centre in the report — is that **only a small fraction of generated
clips pass verification**, and the success rate varies sharply by taxon, so the technique
helps the rare tail rather than uniformly raising the ceiling.

## 📖 Read the interactive explainer

The findings are also presented as an **interactive, scrollytelling reading page** — with
audio A/B comparisons (clean focal vs. messy soundscape recordings), figure annotations that
reveal as you read, an evidence drawer linking each claim back to the report, and a glossary.

[![Interactive explainer — Can Generative AI Improve Bioacoustic Classification?](docs/images/interactive-explainer.png)](https://www.ademartutor.com/research/generative-ai-bioacoustics-rare-species/)

> **▶ [Open the interactive reading page →](https://www.ademartutor.com/research/generative-ai-bioacoustics-rare-species/)**

## What this project demonstrates

A compact, end-to-end audio-ML study that touches the full modern stack:

- **Transfer learning with pretrained audio models** — BirdNET frozen embeddings as a strong, cheap baseline.
- **End-to-end deep learning** — fine-tuning an ImageNet EfficientNet (`timm`) on log-mel spectrograms on GPU.
- **Generative modelling, applied** — using an **AudioLDM 2** latent-diffusion model to synthesise training audio, then **closing the loop with a model-based verification filter** (BirdNET) instead of trusting raw generations.
- **Long-tailed / imbalanced learning** — SMOTE and class-conditioned Gaussian sampling in embedding space, plus rarity-binned analysis to see *where* gains come from.
- **Rigorous evaluation design** — a controlled 2×2 ablation, the competition's macro-AUC metric, deterministic stratified splits, and committed result tables so every number is checkable.
- **Reproducible ML engineering** — embedding caching to avoid recomputation, clean separation of CPU vs. GPU workloads, and a self-contained repo.

## Tech stack

| Area | Tools |
|---|---|
| Deep learning | PyTorch · `timm` (EfficientNet) · TensorFlow-Lite (BirdNET runtime) |
| Generative audio | 🤗 `diffusers` (AudioLDM 2) · `transformers` · `accelerate` · `peft` |
| Classic ML | scikit-learn · `imbalanced-learn` (SMOTE) |
| Audio processing | librosa · soundfile |
| Tooling | Jupyter · Kaggle API · Google Colab (A100/L4) |

---

## Results

Focal-split **macro-AUC** (the BirdCLEF competition metric) on a held-out 20% of `train.csv`.
Every number is read directly from the `*_headline_metrics.csv` files committed under each
`results_*/` folder, so they can be checked without re-running anything.

| Cell | Notebook | Model | Data | Focal macro-AUC |
|---|---|---|---|---|
| A1 | `a1_birdnet_logreg.ipynb` | Frozen BirdNET + logistic regression | Original | 0.9429 |
| A2 | `a2_efficientnet_colab.ipynb` | Fine-tuned EfficientNet (GPU) | Original | 0.9465 |
| B1 | `b1_emb_smote.ipynb` | Frozen + embedding SMOTE | + synthetic | 0.9539 |
| B1 | `b1_gen_sampler.ipynb` | Frozen + Gaussian sampler | + synthetic | 0.9541 |
| B1 | `b1_audioldm2_colab.ipynb` | Frozen + AudioLDM 2 audio | + synthetic | 0.9463 |
| **B2** | `b2_efficientnet_colab.ipynb` | **Fine-tuned EfficientNet + AudioLDM 2** | **+ synthetic** | **0.9549** |

### The 2×2 experiment matrix

The study crosses the *model* (frozen embeddings vs. fine-tuned network) with the *training
data* (original vs. synthetic-augmented). Each cell maps to one or more notebooks under
`notebooks/experiments/`.

| | **A. Frozen BirdNET embeddings** | **B. Fine-tuned CNN** |
|---|---|---|
| **1. Original data** | **A1** — `a1_birdnet_logreg.ipynb` | **A2** — `a2_efficientnet_colab.ipynb` *(headline)*<br>`a2_adapter_finetune.ipynb` *(local fallback)* |
| **2. + synthetic audio** | **B1** — `b1_audioldm2_colab.ipynb`<br>`b1_emb_smote.ipynb` · `b1_gen_sampler.ipynb` | **B2** — `b2_efficientnet_colab.ipynb` *(headline)*<br>`b2_smote_adapter.ipynb` · `b2_gen_adapter.ipynb` |

> **On the local adapter variants.** `a2_adapter_finetune.ipynb`, `b2_smote_adapter.ipynb`,
> and `b2_gen_adapter.ipynb` implement a closed-form CORAL+LDA adapter that performs *no*
> gradient training — they exist only because the development machine (Apple Silicon, no
> CUDA) cannot run end-to-end backprop, and they score lower (~0.92–0.93). The genuine
> end-to-end fine-tune is the **EfficientNet** trained on Colab GPUs (A2/B2). This is stated
> plainly rather than glossed over.

### Where the synthetic data actually helps

![Macro-AUC by class support](report/figures/auc_by_support.png)

Mean per-class AUC binned by how many training recordings each species has. The synthetic
benefit is **concentrated in the low-support bins** — the rare tail — while well-represented
classes were already near-ceiling. This is the core finding: generative augmentation is a
*tail* intervention, not a uniform lift.

The `results_*/` folders also contain the full five-metric panel (macro-AUC, top-1 accuracy,
top-5 recall, macro-F1 at 0.5, tuned macro-F1), per-class AUC tables, top-confusion tables,
and the rarity-binned comparisons (`*_vs_a1_rarity.csv`, `*_vs_a2_rarity.csv`,
`*_4way_rarity.csv`).

---

## Repository layout

```
birdclef-2026-synthetic-audio-augmentation/
├── README.md                 ← you are here
├── requirements.txt          ← Python deps for the local (CPU) notebooks
├── requirements-colab.txt    ← extra deps for the GPU / Colab notebooks
├── LICENSE-NOTE.md           ← licensing of code, data, and pretrained models
├── .gitignore
├── data/
│   └── README.md             ← how to download BirdCLEF-2026 and where to put it
├── notebooks/
│   ├── experiments/          ← the 10 experiment notebooks + Colab build scripts
│   │   ├── a1_birdnet_logreg.ipynb
│   │   ├── a2_adapter_finetune.ipynb        a2_efficientnet_colab.ipynb
│   │   ├── b1_emb_smote.ipynb   b1_gen_sampler.ipynb   b1_audioldm2_colab.ipynb
│   │   ├── b2_smote_adapter.ipynb  b2_gen_adapter.ipynb  b2_efficientnet_colab.ipynb
│   │   ├── b_audioldm2_generate_colab.ipynb ← generates + filters the synthetic audio
│   │   ├── _build_*.py                       ← regenerate the Colab notebooks from source
│   │   └── results_*/                        ← committed result CSVs and NPZ predictions
│   └── eda/                  ← exploratory analysis + the scripts that build report figures
│       ├── birdclef_2026_eda.ipynb   auc_by_support.ipynb
│       ├── aug_panels.ipynb          synth_vs_real.ipynb
│       └── _extract_eda_figs.py
└── report/
    ├── main.pdf              ← the full 31-page report
    ├── main.tex   references.bib
    └── figures/             ← all figures used in the report
```

The dataset itself is **not** included (see [Data](#data-not-included) below). When you
download it, it goes under `notebooks/data/`, which keeps the notebooks' relative paths
working unchanged.

---

## Reproduction

<details>
<summary><b>Click to expand: environments, data download, and step-by-step run order</b></summary>

### Two execution environments

The notebooks run in one of two environments depending on whether they need a GPU.

**1. Local Jupyter (macOS / Linux, no GPU).** These use **relative paths** — each notebook
resolves the data as `NOTEBOOK_DIR.parent / "data"` and writes outputs to `results_*/` beside
itself.

- `a1_birdnet_logreg.ipynb`
- `a2_adapter_finetune.ipynb`
- `b1_emb_smote.ipynb`, `b1_gen_sampler.ipynb`
- `b2_smote_adapter.ipynb`, `b2_gen_adapter.ipynb`
- All four `eda/` notebooks

Install: `pip install -r requirements.txt`. The first run extracts BirdNET embeddings (slow,
~hours); these are cached to `notebooks/data/cache_a1/` and reused on later runs (minutes).

**2. Google Colab (A100 / L4 GPU).** The genuine end-to-end fine-tune and the diffusion
generator need a GPU. These use `/content/` paths and mount Google Drive for checkpoints;
upload your `kaggle.json` when the data cell asks.

- `a2_efficientnet_colab.ipynb`, `b2_efficientnet_colab.ipynb`
- `b1_audioldm2_colab.ipynb`
- `b_audioldm2_generate_colab.ipynb`

Install (Colab preinstalls most): `pip install -r requirements-colab.txt`. Each Colab
notebook ends by zipping its `results_*/` folder to Drive; download it and drop it into
`notebooks/experiments/` so the comparison tables and EDA figures pick up the new column. The
`_build_*.py` scripts regenerate the Colab notebooks from a single Python source so they stay
diff-friendly — you do not need to run them to reproduce results.

### Data (not included)

The BirdCLEF-2026 dataset (~45 GB) is governed by Kaggle competition rules and is **not
redistributed here**. See **[`data/README.md`](data/README.md)** for the full steps. In short:

1. Accept the BirdCLEF-2026 competition rules on Kaggle.
2. `pip install kaggle` and place your `kaggle.json` API token.
3. `kaggle competitions download -c birdclef-2026`
4. Unzip into `notebooks/data/birdclef-2026/`.

You need roughly **40 GB of free disk** for the extracted dataset.

### Run order (there is a dependency chain)

1. **A1 first** — `a1_birdnet_logreg.ipynb`. It caches BirdNET embeddings to
   `notebooks/data/cache_a1/` and writes `results_a1/a1_lr_predictions.npz`. The B1
   embedding-augmentation notebooks **read this file**, so A1 must run before them.
2. **B1 (embedding augmentation)** — `b1_emb_smote.ipynb`, `b1_gen_sampler.ipynb`. They reuse
   A1's cache and split, so they run in minutes.
3. **A2 / B2 (GPU)** — on Colab: `a2_efficientnet_colab.ipynb`, then
   `b2_efficientnet_colab.ipynb`. `b_audioldm2_generate_colab.ipynb` generates and
   BirdNET-filters the synthetic audio that `b1_audioldm2_colab.ipynb` and
   `b2_efficientnet_colab.ipynb` consume — run the generator before those two.
4. **Local adapter fallbacks** (optional) — `a2_adapter_finetune.ipynb`,
   `b2_smote_adapter.ipynb`, `b2_gen_adapter.ipynb`. CPU, reuse the A1 cache.
5. **EDA / figures last** — the `eda/` notebooks read the `results_*/` folders (e.g.
   `auc_by_support.ipynb` reads `results_a1` and `results_b2_efficientnet_gpu`) and write the
   figures into `report/figures/`.

Because the committed `results_*/` files already contain every metric and prediction, you can
also just inspect those and rebuild the figures without re-running the heavy models.

### Expected runtimes

| Step | Hardware | First run | Cached run |
|---|---|---|---|
| BirdNET embedding extraction (A1) | CPU | ~hours | — (cached) |
| A1 / B1 classifiers | CPU | minutes | minutes |
| EfficientNet fine-tune (A2 / B2) | Colab A100 / L4 | ~1–3 h | — |
| AudioLDM 2 generation | Colab A100 / L4 | ~hours | — |

The generated synthetic audio (~24 MB) is not committed; regenerate it with
`b_audioldm2_generate_colab.ipynb`. Its manifest
(`results_birdclef2026_audioldm2/audioldm2_manifest.csv`) **is** included so you can inspect
what was generated and which clips passed the BirdNET filter.

</details>

---

## The report

The full writeup — related work, method, and the discussion of why synthetic data helps the
rare tail but not every taxon — is in **[`report/main.pdf`](report/main.pdf)**. The LaTeX
source (`report/main.tex`, `report/references.bib`) is included; it uses
`\graphicspath{{figures/}}`, so it compiles in place with `report/figures/`.

## Citation, acknowledgements, and license

This work uses the following datasets, models, and methods — please cite their original
sources (full entries in `report/references.bib`):

- **BirdCLEF 2026** — Kaggle competition dataset (Pantanal PAM recordings).
- **BirdNET** — pretrained audio embedding / classification model.
- **AudioLDM 2** — text-to-audio latent diffusion model used to generate synthetic clips.
- **EfficientNet** (via `timm`) — the fine-tuned spectrogram CNN backbone.
- **SMOTE** — synthetic minority over-sampling, used here in embedding space.

The experiment code was written for **COMPX525 Deep Learning, Assignment 2** (University of
Waikato). The dataset and pretrained models belong to their respective owners and are used
under their own licenses — see [`LICENSE-NOTE.md`](LICENSE-NOTE.md).
