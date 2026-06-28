# Data: BirdCLEF-2026

The experiments use the Kaggle **BirdCLEF 2026** dataset. It is **not included in this
repository** for two reasons:

1. **Licensing.** The dataset is governed by the BirdCLEF-2026 Kaggle competition rules and
   may not be redistributed. You must download it yourself after accepting those rules.
2. **Size.** The full dataset is roughly **45 GB** (a ~15 GB zip that expands to ~30 GB of
   audio), far beyond what should live in a Git repository.

This folder is a placeholder. The notebooks expect the data under `notebooks/data/`, not
here — see the layout below.

---

## Download steps

1. **Accept the competition rules.** Sign in to Kaggle and open the
   [BirdCLEF 2026 competition page](https://www.kaggle.com/competitions/birdclef-2026), then
   click **Join Competition / Accept Rules**. Downloads fail until you do this.

2. **Install and authenticate the Kaggle CLI.**
   ```bash
   pip install kaggle
   ```
   Create an API token on Kaggle (**Account → Settings → API → Create New API Token**). This
   downloads `kaggle.json`. Place it at `~/.kaggle/kaggle.json` and restrict permissions:
   ```bash
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
   chmod 600 ~/.kaggle/kaggle.json
   ```

3. **Download the dataset.**
   ```bash
   kaggle competitions download -c birdclef-2026
   ```

4. **Unzip into the expected location.** From the repository root:
   ```bash
   mkdir -p notebooks/data/birdclef-2026
   unzip birdclef-2026.zip -d notebooks/data/birdclef-2026
   ```
   The A1 notebook also performs an idempotent unzip if it finds the zip at
   `notebooks/data/birdclef-2026.zip`.

You need roughly **40 GB of free disk** for the extracted files.

---

## Expected on-disk layout

After unzipping, the notebooks expect (paths relative to the repository root):

```
notebooks/
└── data/
    ├── birdclef-2026/
    │   ├── train.csv                       # ~35,549 focal recordings + metadata
    │   ├── taxonomy.csv                    # species hierarchy (234 target classes)
    │   ├── sample_submission.csv           # defines the 234 output columns
    │   ├── train_soundscapes_labels.csv    # PAM soundscape window labels
    │   ├── train_audio/                    # focal recordings (.ogg)
    │   ├── train_soundscapes/              # soundscape recordings (.ogg)
    │   └── test_soundscapes/               # test soundscapes (unlabeled)
    └── cache_a1/                           # BirdNET embeddings (created on first A1 run)
```

`cache_a1/` is created automatically the first time you run `a1_birdnet_logreg.ipynb`; it
stores the extracted BirdNET embeddings so later notebooks (B1 variants, the adapters) do
not have to recompute them.

### On Colab

The GPU notebooks download the data directly inside Colab using the Kaggle CLI and your
uploaded `kaggle.json`, extracting to `/content/birdclef-2026/`. They mount Google Drive to
persist checkpoints and results. You do not need to download the dataset locally to run the
Colab notebooks.
