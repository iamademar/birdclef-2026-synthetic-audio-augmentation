"""Generator for a2_efficientnet_colab.ipynb.

Run once locally to emit the notebook. Kept in the repo so the notebook is
reproducible / diff-able as plain Python rather than raw JSON.
"""
import json
from pathlib import Path

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.splitlines(keepends=True)})


# ─────────────────────────────────────────────────────────────────────────────
md(r"""# A2 (GPU) — End-to-end fine-tuned CNN on mel-spectrograms

**Cell in the experimental matrix:** A2 (fine-tuned model, original data, no synthetic).

This is the **real, GPU-trained** version of the A2 cell. It replaces the local
`a2_adapter_finetune` notebook's closed-form CORAL+LDA adapter (which did *no*
gradient training, forced by Apple-Silicon hardware limits) with a genuine
**end-to-end fine-tune**: an ImageNet-pretrained `timm` EfficientNet, fully
unfrozen, trained by backpropagation on 224×224 log-mel-spectrograms.

| | A. Frozen BirdNET embeddings | B. Fine-tuned CNN |
| --- | --- | --- |
| **1. Original data** | A1 | **A2 (this notebook)** |
| **2. + synthetic** | B1 | B2 |

### Why an EfficientNet and not "fine-tune BirdNET"?
BirdNET ships as a **non-trainable TFLite** model, and Perch 2.0's feature
extractor is likewise frozen (its `.train()` only fits a shallow head). Neither
permits end-to-end backprop. The standard, literature-endorsed BirdCLEF pipeline —
and the honest way to satisfy the brief's *"train an architecture of your choice
from scratch, or finetune BirdNet"* — is to **fine-tune an ImageNet backbone on
bird spectrograms**. BirdNET therefore remains the *embedding* model for A1/B1;
the *fine-tuned* model for A2 is this EfficientNet. State this explicitly in the report.

### Brief compliance (kept identical to A1/A2)
- **80/20 split of `train.csv`**, stratified by `primary_label`, `random_state=42`.
- **Classes with exactly 1 sample are forced into val** (so B2 can later measure synthetic rescue).
- Class set = all 234 columns of `sample_submission.csv`.
- Soundscape labels are **auxiliary training data** (10× weighted), never validation.
- **Macro-AUC** is the primary metric (Kaggle's metric). The same 5-metric panel as A1 is reported.

---

## How to run (Colab Pro, A100/L4)
1. **Runtime → Change runtime type → A100 (or L4) GPU.**
2. Upload your **`kaggle.json`** when the data cell asks (Account → Create New API Token on Kaggle),
   and make sure you've **accepted the birdclef-2026 competition rules** on the website first.
3. **Runtime → Run all.** Checkpoints + final artifacts are written to Google Drive (mounted below).
4. When done, the last cell zips `results_a2_efficientnet_gpu/` to Drive — download it and drop it
   into `notebooks/experiments/` in the repo so the A1/A2/B1/B2 comparison table picks up the new A2 column.

> **Expected result:** single-model focal macro-AUC ≈ **0.85–0.92**. This may tie or land slightly
> below A1's 0.943 — that is an honest, defensible outcome (see the summary cell). It is now a
> *true* end-to-end fine-tune, architecturally distinct from A1's frozen-embedding logreg.
""")

# 1. Runtime + deps ───────────────────────────────────────────────────────────
md("## 1. Runtime check + dependencies")

code(r"""# Confirm we're on a GPU runtime. If this prints 'False', switch to a GPU runtime first.
import subprocess
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout or 'no nvidia-smi')
import torch
print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')
assert torch.cuda.is_available(), 'No GPU — set Runtime > Change runtime type > GPU (A100/L4).'""")

code(r"""# Deps. timm = pretrained backbones; torchaudio/librosa/soundfile = audio I/O + mel-spectrograms.
import sys, subprocess
def pip(*pkgs):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *pkgs])
pip('timm', 'soundfile', 'librosa', 'kaggle')
print('deps OK')""")

code(r"""# Mount Drive for checkpoints + final artifacts (survives disconnects).
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
DRIVE_DIR = Path('/content/drive/MyDrive/birdclef2026_a2'); DRIVE_DIR.mkdir(parents=True, exist_ok=True)
print('Drive dir:', DRIVE_DIR)""")

code(r"""# Seeds + config — one place to tweak.
import os, random, numpy as np, torch
RANDOM_SEED = 42
random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED); torch.cuda.manual_seed_all(RANDOM_SEED)

CFG = dict(
    backbone   = 'tf_efficientnet_b0_ns',  # bump to 'tf_efficientnet_b3_ns' on A100 for more capacity
    img_size   = 224,
    sr         = 32_000,   # competition audio sample rate
    win_sec    = 5.0,      # 5-second windows (matches PAM test windows + A1/A2 focal window)
    n_mels     = 128,
    n_fft      = 1024,
    hop_length = 512,
    fmin       = 50,
    fmax       = 16_000,
    batch_size = 64,       # A100 can go higher; L4 may need 32
    epochs     = 12,
    lr         = 1e-3,
    weight_decay = 1e-4,
    warmup_epochs = 1,
    mixup_alpha = 0.15,
    sscape_weight = 10.0,  # mirrors A1/A2 SSCAPE_WEIGHT
    num_workers = 4,
)
DEVICE = 'cuda'
print(CFG)""")

# 2. Data download ────────────────────────────────────────────────────────────
md(r"""## 2. Download the dataset (Kaggle API)

Uploads your `kaggle.json`, then pulls + unzips `birdclef-2026` into Colab local disk.
Idempotent: re-running skips the download if the data is already extracted.""")

code(r"""from pathlib import Path
import os, subprocess, json

DATA_DIR = Path('/content/birdclef-2026')
SIGNATURE = ['train.csv', 'taxonomy.csv', 'sample_submission.csv']

def have_data():
    return DATA_DIR.exists() and all((DATA_DIR / s).exists() for s in SIGNATURE)

if have_data():
    print('Dataset already present at', DATA_DIR)
else:
    # Place kaggle.json
    kpath = Path.home() / '.kaggle' / 'kaggle.json'
    if not kpath.exists():
        from google.colab import files
        print('Upload your kaggle.json now:')
        up = files.upload()
        kpath.parent.mkdir(parents=True, exist_ok=True)
        kpath.write_bytes(list(up.values())[0]); os.chmod(kpath, 0o600)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print('Downloading birdclef-2026 (~16 GB)…')
    subprocess.check_call(['kaggle', 'competitions', 'download', '-c', 'birdclef-2026',
                           '-p', '/content'])
    print('Unzipping…')
    subprocess.check_call(['unzip', '-q', '-o', '/content/birdclef-2026.zip', '-d', str(DATA_DIR)])
    # Some competition zips nest one level — normalise.
    if not have_data():
        for child in DATA_DIR.iterdir():
            if child.is_dir() and all((child / s).exists() for s in SIGNATURE):
                DATA_DIR = child; break
    assert have_data(), f'Data not found under {DATA_DIR} after unzip.'
print('DATA_DIR =', DATA_DIR)

TRAIN_AUDIO       = DATA_DIR / 'train_audio'
TRAIN_SOUNDSCAPES = DATA_DIR / 'train_soundscapes'
OUT_DIR = Path('/content/results_a2_efficientnet_gpu'); OUT_DIR.mkdir(exist_ok=True)
for p in [TRAIN_AUDIO, TRAIN_SOUNDSCAPES]:
    print(f'{p.name:20s} exists={p.exists()}')""")

# 3. Metadata + labels (verbatim logic from a2 cells 6/12) ────────────────────
md(r"""## 3. Metadata, class set, and labels

Reproduces the **exact** label/class logic from the local A1/A2 notebooks so this run is
numerically comparable.""")

code(r"""import re, pandas as pd, numpy as np

train      = pd.read_csv(DATA_DIR / 'train.csv')
taxonomy   = pd.read_csv(DATA_DIR / 'taxonomy.csv')
sample_sub = pd.read_csv(DATA_DIR / 'sample_submission.csv')
sscape_lbl = pd.read_csv(DATA_DIR / 'train_soundscapes_labels.csv')

PRIMARY_LABELS = sample_sub.columns[1:].tolist()
N_CLASSES      = len(PRIMARY_LABELS)
label_to_idx   = {c: i for i, c in enumerate(PRIMARY_LABELS)}
CLASS_NAME_MAP = taxonomy.set_index('primary_label')['class_name'].to_dict()
print(f'Classes (submission): {N_CLASSES} | train rows: {len(train):,} | soundscape rows: {len(sscape_lbl):,}')

# Soundscape multi-hot (cell 6 logic)
def split_labels(s):
    if pd.isna(s): return []
    return [t.strip() for t in str(s).split(';') if t.strip()]
sscape_lbl['labels'] = sscape_lbl['primary_label'].apply(split_labels)
Y_SS = np.zeros((len(sscape_lbl), N_CLASSES), dtype=np.uint8)
for i, lbls in enumerate(sscape_lbl['labels']):
    for lbl in lbls:
        if lbl in label_to_idx:
            Y_SS[i, label_to_idx[lbl]] = 1

# Focal multi-hot from primary + secondary (cell 12 logic)
def parse_secondary(s):
    if pd.isna(s) or s in ('[]', ''): return []
    try:
        return eval(s) if str(s).startswith('[') else str(s).split(';')
    except Exception:
        return []
Y_FOCAL = np.zeros((len(train), N_CLASSES), dtype=np.uint8)
for i, r in train.iterrows():
    if r['primary_label'] in label_to_idx:
        Y_FOCAL[i, label_to_idx[r['primary_label']]] = 1
    for lbl in parse_secondary(r['secondary_labels']):
        if lbl in label_to_idx:
            Y_FOCAL[i, label_to_idx[lbl]] = 1
print('Y_FOCAL', Y_FOCAL.shape, '| Y_SS', Y_SS.shape)""")

# 4. Split (verbatim from a2 cell 7) ──────────────────────────────────────────
md(r"""## 4. Brief-compliant 80/20 split (identical to A1/A2)

Same stratified split with 1-sample classes forced into val and `random_state=42` — so the
validation set is the **same rows** as A1, making A1↔A2 a clean comparison. Asserts guard parity.""")

code(r"""from sklearn.model_selection import train_test_split

label_counts       = train['primary_label'].value_counts()
one_sample_classes = set(label_counts[label_counts == 1].index)
one_sample_mask    = train['primary_label'].isin(one_sample_classes).to_numpy()

multi_idx = np.where(~one_sample_mask)[0]
multi_train_idx, multi_val_idx = train_test_split(
    multi_idx, test_size=0.20,
    stratify=train.iloc[multi_idx]['primary_label'], random_state=RANDOM_SEED)
one_sample_idx = np.where(one_sample_mask)[0]
val_idx   = np.concatenate([multi_val_idx, one_sample_idx])
train_idx = multi_train_idx

print(f'train: {len(train_idx):,} ({len(train_idx)/len(train)*100:.1f}%) | '
      f'val: {len(val_idx):,} ({len(val_idx)/len(train)*100:.1f}%)')
print(f'1-sample classes forced into val: {len(one_sample_classes)}')
# Parity guard — these should match the local A1 run.
assert len(one_sample_classes) >= 1
assert set(train.iloc[one_sample_idx]['primary_label']) == one_sample_classes""")

# 5. Spectrogram dataset ──────────────────────────────────────────────────────
md(r"""## 5. Spectrogram dataset + augmentation

Each item: read a `win_sec` window from the `.ogg`, make a log-mel-spectrogram, normalise, resize to
224×224, stack to 3 channels for the ImageNet backbone. Soundscape segments are appended to **train**
with a 10× sampling weight (mirrors A1/A2). Augmentation (SpecAugment-style masking + gain jitter) is
applied on **train only**; mixup is applied in the training loop.""")

code(r"""import torch, numpy as np, librosa, soundfile as sf
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torch.nn.functional as F

mel_kw = dict(sr=CFG['sr'], n_fft=CFG['n_fft'], hop_length=CFG['hop_length'],
              n_mels=CFG['n_mels'], fmin=CFG['fmin'], fmax=CFG['fmax'])
WIN = int(CFG['sr'] * CFG['win_sec'])

def load_window(path, start_sec=0.0):
    try:
        info = sf.info(str(path))
        start = int(start_sec * info.samplerate)
        wav, sr = sf.read(str(path), start=start, frames=int(CFG['win_sec'] * info.samplerate),
                          dtype='float32', always_2d=False)
    except Exception:
        return np.zeros(WIN, dtype=np.float32)
    if wav.ndim > 1: wav = wav.mean(1)
    if sr != CFG['sr']:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=CFG['sr'])
    if len(wav) < WIN: wav = np.pad(wav, (0, WIN - len(wav)))
    return wav[:WIN].astype(np.float32)

def to_melimg(wav):
    m = librosa.feature.melspectrogram(y=wav, **mel_kw)
    m = librosa.power_to_db(m, ref=np.max)
    m = (m - m.mean()) / (m.std() + 1e-6)      # per-sample standardise
    t = torch.from_numpy(m).unsqueeze(0).unsqueeze(0)            # (1,1,mel,time)
    t = F.interpolate(t, size=(CFG['img_size'], CFG['img_size']),
                      mode='bilinear', align_corners=False)[0]   # (1,224,224)
    return t.repeat(3, 1, 1)                                     # (3,224,224)

def spec_augment(img, n_mask=2, max_w=24):
    for _ in range(n_mask):                                     # freq masks
        w = int(torch.randint(0, max_w, (1,))); f0 = int(torch.randint(0, img.shape[1]-w, (1,)))
        img[:, f0:f0+w, :] = 0
    for _ in range(n_mask):                                     # time masks
        w = int(torch.randint(0, max_w, (1,))); t0 = int(torch.randint(0, img.shape[2]-w, (1,)))
        img[:, :, t0:t0+w] = 0
    return img

class SpecDS(Dataset):
    # rows: list of dicts {path, start_sec, y(np.float32 N_CLASSES)}. train=True enables aug.
    def __init__(self, rows, train=True):
        self.rows = rows; self.train = train
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        img = to_melimg(load_window(r['path'], r['start_sec']))
        if self.train:
            img = spec_augment(img)
            img = img * (0.9 + 0.2 * torch.rand(1))             # gain jitter
        return img, torch.from_numpy(r['y'])""")

code(r"""# Build row lists. Focal: window starts at 0.0 (as in A1/A2). Soundscape: the labelled 5s offset.
def focal_rows(idx_array):
    out = []
    for i in idx_array:
        out.append({'path': TRAIN_AUDIO / train.iloc[i]['filename'],
                    'start_sec': 0.0, 'y': Y_FOCAL[i].astype(np.float32)})
    return out

train_rows = focal_rows(train_idx)
val_rows   = focal_rows(val_idx)

# Soundscape rows -> train only.
ss_rows = []
for i, r in sscape_lbl.iterrows():
    start = pd.to_timedelta(r['start']).total_seconds() if 'start' in r and pd.notna(r['start']) else 0.0
    ss_rows.append({'path': TRAIN_SOUNDSCAPES / r['filename'],
                    'start_sec': float(start), 'y': Y_SS[i].astype(np.float32)})
train_rows_all = train_rows + ss_rows

# Sampling weights: focal=1, soundscape=10 (mirrors SSCAPE_WEIGHT).
sample_w = np.concatenate([np.ones(len(train_rows)),
                           np.full(len(ss_rows), CFG['sscape_weight'])]).astype(np.float64)
sampler = WeightedRandomSampler(torch.from_numpy(sample_w), num_samples=len(train_rows_all),
                                replacement=True)

train_ds = SpecDS(train_rows_all, train=True)
val_ds   = SpecDS(val_rows,       train=False)
train_dl = DataLoader(train_ds, batch_size=CFG['batch_size'], sampler=sampler,
                      num_workers=CFG['num_workers'], pin_memory=True, drop_last=True)
val_dl   = DataLoader(val_ds, batch_size=CFG['batch_size'], shuffle=False,
                      num_workers=CFG['num_workers'], pin_memory=True)
print(f'train rows (focal+ss): {len(train_rows_all):,} | val rows: {len(val_rows):,}')""")

# 6. Model + training ─────────────────────────────────────────────────────────
md(r"""## 6. Model + fine-tune loop

`timm` EfficientNet, ImageNet-pretrained, **fully unfrozen** → genuine end-to-end fine-tune.
Multi-label `BCEWithLogitsLoss` with per-class `pos_weight` for imbalance, mixup, AMP, AdamW +
cosine schedule with warmup, best-on-val-macro-AUC checkpointing to Drive.""")

code(r"""import timm, math, time
from sklearn.metrics import roc_auc_score

model = timm.create_model(CFG['backbone'], pretrained=True, num_classes=N_CLASSES).to(DEVICE)

# pos_weight from focal-train prevalence (clamped) — helps rare classes.
pos = Y_FOCAL[train_idx].sum(0).astype(np.float64)
neg = len(train_idx) - pos
pos_weight = torch.tensor(np.clip(neg / np.clip(pos, 1, None), 1.0, 50.0),
                          dtype=torch.float32, device=DEVICE)
criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
steps_per_epoch = len(train_dl); total_steps = steps_per_epoch * CFG['epochs']
warmup_steps = steps_per_epoch * CFG['warmup_epochs']
def lr_at(step):
    if step < warmup_steps: return step / max(1, warmup_steps)
    p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * p))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
scaler = torch.cuda.amp.GradScaler()

def quick_val_auc(p, y):
    keep = y.sum(0) >= 1
    if keep.sum() == 0: return float('nan')
    return roc_auc_score(y[:, keep], p[:, keep], average='macro')""")

code(r"""def mixup(x, y, alpha):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    perm = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[perm], y, y[perm], lam

@torch.no_grad()
def evaluate():
    model.eval(); ps, ys = [], []
    for img, y in val_dl:
        with torch.cuda.amp.autocast():
            logit = model(img.to(DEVICE, non_blocking=True))
        ps.append(torch.sigmoid(logit).float().cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ps), np.concatenate(ys)

best_auc, best_path = -1.0, DRIVE_DIR / 'a2_efficientnet_best.pt'
step = 0
for epoch in range(CFG['epochs']):
    model.train(); t0 = time.time(); run = 0.0
    for img, y in train_dl:
        img = img.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
        xm, ya, yb, lam = mixup(img, y, CFG['mixup_alpha'])
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
            logit = model(xm)
            loss = lam * criterion(logit, ya) + (1 - lam) * criterion(logit, yb)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        run += loss.item(); step += 1
    p_val, y_val_e = evaluate(); auc = quick_val_auc(p_val, y_val_e)
    print(f'epoch {epoch+1:2d}/{CFG["epochs"]} | loss {run/steps_per_epoch:.4f} '
          f'| val macro-AUC {auc:.4f} | {time.time()-t0:.0f}s')
    if auc > best_auc:
        best_auc = auc
        # Store metadata as plain Python types (no numpy scalars) so the checkpoint
        # loads cleanly under PyTorch 2.6+ weights_only as well.
        torch.save({'model': model.state_dict(), 'cfg': CFG,
                    'epoch': int(epoch), 'auc': float(auc)}, best_path)
        print(f'  ↳ new best ({auc:.4f}) saved to {best_path}')
print('BEST val macro-AUC:', round(best_auc, 4))""")

# 7. Evaluate with the A1/A2 metric panel ─────────────────────────────────────
md(r"""## 7. Evaluate — identical 5-metric panel to A1/A2

These functions are copied **verbatim** from `a2_adapter_finetune.ipynb` (cell 16) so the numbers are
directly comparable across A1/A2/B1/B2.""")

code(r"""from sklearn.metrics import roc_auc_score, f1_score

def macro_auc(y_true, y_score, min_pos=1):
    keep = y_true.sum(axis=0) >= min_pos
    if keep.sum() == 0: return float('nan'), 0
    return roc_auc_score(y_true[:, keep], y_score[:, keep], average='macro'), int(keep.sum())

def top_k_accuracy(y_true, y_score, k=1):
    keep = y_true.sum(axis=1) > 0
    if keep.sum() == 0: return float('nan'), 0
    yt, ys = y_true[keep], y_score[keep]
    idx = np.argpartition(-ys, kth=min(k, ys.shape[1]-1), axis=1)[:, :k]
    hits = np.array([yt[i, idx[i]].any() for i in range(len(yt))])
    return float(hits.mean()), int(keep.sum())

def macro_f1_at_threshold(y_true, y_score, threshold=0.5, min_pos=1):
    keep = y_true.sum(axis=0) >= min_pos
    if keep.sum() == 0: return float('nan'), 0
    yp = (y_score[:, keep] >= threshold).astype(np.uint8)
    return float(f1_score(y_true[:, keep], yp, average='macro', zero_division=0)), int(keep.sum())

def tune_per_class_thresholds(y_true, y_score, grid=None, min_pos=2):
    if grid is None:
        grid = np.arange(0.10, 0.91, 0.05)
    n = y_true.shape[1]; thr = np.full(n, 0.5, np.float32)
    for ci in range(n):
        y = y_true[:, ci]
        if y.sum() < min_pos: continue
        p = y_score[:, ci]; best_f1, best_t = 0.0, 0.5
        for t in grid:
            yp = (p >= t).astype(np.uint8)
            tp = int(((yp==1)&(y==1)).sum()); fp = int(((yp==1)&(y==0)).sum()); fn = int(((yp==0)&(y==1)).sum())
            if tp+fp==0 or tp+fn==0: continue
            prec, rec = tp/(tp+fp), tp/(tp+fn)
            f1 = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0
            if f1 > best_f1: best_f1, best_t = f1, t
        thr[ci] = best_t
    return thr

def macro_f1_tuned(y_true, y_score, thr, min_pos=1):
    keep = y_true.sum(axis=0) >= min_pos
    if keep.sum() == 0: return float('nan'), 0
    yp = (y_score[:, keep] >= thr[keep][None, :]).astype(np.uint8)
    return float(f1_score(y_true[:, keep], yp, average='macro', zero_division=0)), int(keep.sum())

def report_panel(y_true, y_score, label, thr=None):
    auc,_ = macro_auc(y_true, y_score); t1,_ = top_k_accuracy(y_true, y_score, 1)
    t5,_ = top_k_accuracy(y_true, y_score, 5); f5,_ = macro_f1_at_threshold(y_true, y_score, 0.5)
    if thr is None: thr = tune_per_class_thresholds(y_true, y_score)
    ft,_ = macro_f1_tuned(y_true, y_score, thr)
    print(f'─── {label} ───')
    print(f'  macro AUC          = {auc:.4f}')
    print(f'  top-1 accuracy     = {t1:.4f}')
    print(f'  top-5 macro recall = {t5:.4f}')
    print(f'  macro F1 @ 0.5     = {f5:.4f}')
    print(f'  macro F1 (tuned)   = {ft:.4f}  [biased upward]')
    return dict(auc=auc, top1=t1, top5=t5, f1_at_05=f5, f1_tuned=ft, thresholds=thr)""")

code(r"""# Load best checkpoint, predict on focal val (primary) and soundscape (biased PAM panel).
# weights_only=False is safe — this is our own checkpoint written above.
# (PyTorch 2.6 defaults weights_only=True, which rejects the cfg/float metadata we stored.)
ckpt = torch.load(best_path, map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt['model']); model.eval()

P_val, Y_val = evaluate()                       # focal val
print('Loaded best epoch', ckpt['epoch']+1, '| stored val AUC', round(ckpt['auc'],4), '\n')
metrics_focal = report_panel(Y_val, P_val, 'Focal val (primary, brief-compliant)')

# Biased PAM panel: predict on the soundscape segments (they were in TRAIN — biased upward).
@torch.no_grad()
def predict_rows(rows):
    ds = SpecDS(rows, train=False); dl = DataLoader(ds, batch_size=CFG['batch_size'],
                shuffle=False, num_workers=CFG['num_workers'])
    ps = []
    for img,_ in dl:
        with torch.cuda.amp.autocast(): ps.append(torch.sigmoid(model(img.to(DEVICE))).float().cpu().numpy())
    return np.concatenate(ps)
P_ss = predict_rows(ss_rows)
print()
metrics_pam = report_panel(Y_SS, P_ss, 'Soundscape PAM (biased — was in training)')""")

# 8. Save artifacts in the A2 schema ──────────────────────────────────────────
md(r"""## 8. Save artifacts (same schema as the local A2)

Writes the predictions `.npz` with the **same keys** as
`results_a2_adapter_finetune/a2_adapter_predictions.npz`, plus the 4 analysis CSVs, into
`results_a2_efficientnet_gpu/`. The downstream A1/A2/B1/B2 table and rarity code then populate the A2
column unchanged. Finally zips the folder to Drive for download.""")

code(r"""import pandas as pd, shutil

np.savez(
    OUT_DIR / 'a2_adapter_predictions.npz',
    y_val=Y_val, p_val=P_val,
    val_filenames=train.iloc[val_idx]['filename'].to_numpy(),
    val_primary_labels=train.iloc[val_idx]['primary_label'].to_numpy(),
    y_ss=Y_SS, p_ss=P_ss,
    focal_auc=metrics_focal['auc'], focal_top1=metrics_focal['top1'], focal_top5=metrics_focal['top5'],
    focal_f1_at_05=metrics_focal['f1_at_05'], focal_f1_tuned=metrics_focal['f1_tuned'],
    focal_thresholds=metrics_focal['thresholds'],
    pam_auc=metrics_pam['auc'], pam_top1=metrics_pam['top1'], pam_top5=metrics_pam['top5'],
    pam_f1_at_05=metrics_pam['f1_at_05'], pam_f1_tuned=metrics_pam['f1_tuned'],
)

# Headline CSV (same shape as a2_adapter_finetune_headline_metrics.csv)
pd.DataFrame([
    dict(split='focal', macro_auc=metrics_focal['auc'], top1_acc=metrics_focal['top1'],
         top5_recall=metrics_focal['top5'], macro_f1_at_05=metrics_focal['f1_at_05'],
         macro_f1_tuned=metrics_focal['f1_tuned']),
    dict(split='pam', macro_auc=metrics_pam['auc'], top1_acc=metrics_pam['top1'],
         top5_recall=metrics_pam['top5'], macro_f1_at_05=metrics_pam['f1_at_05'],
         macro_f1_tuned=metrics_pam['f1_tuned']),
]).set_index('split').to_csv(OUT_DIR / 'a2_efficientnet_gpu_headline_metrics.csv')

# Per-class AUC CSV
rows = []
for ci, name in enumerate(PRIMARY_LABELS):
    npos = int(Y_val[:, ci].sum())
    if npos < 1: continue
    try: auc = roc_auc_score(Y_val[:, ci], P_val[:, ci])
    except ValueError: auc = float('nan')
    rows.append(dict(**{'class': name}, taxon=CLASS_NAME_MAP.get(name, '?'),
                     n_pos_val=npos, n_pos_train=int(Y_FOCAL[train_idx][:, ci].sum()), auc=auc))
pd.DataFrame(rows).dropna(subset=['auc']).sort_values('auc', ascending=False)\
    .to_csv(OUT_DIR / 'a2_efficientnet_gpu_per_class_auc.csv', index=False)

# Top confusions CSV
top1 = P_val.argmax(1)
dfc = pd.DataFrame({'true_label': train.iloc[val_idx]['primary_label'].to_numpy(),
                    'top1_pred': [PRIMARY_LABELS[i] for i in top1]})
dfc = dfc[dfc.true_label != dfc.top1_pred]
dfc.groupby(['true_label','top1_pred']).size().reset_index(name='count')\
   .sort_values('count', ascending=False).head(20)\
   .to_csv(OUT_DIR / 'a2_efficientnet_gpu_top_confusions.csv', index=False)

# 1-sample rows CSV
osr = dfc.copy()  # not used directly; build proper one-sample table below
one_df = pd.DataFrame({
    'filename': train.iloc[val_idx]['filename'].to_numpy(),
    'true_label': train.iloc[val_idx]['primary_label'].to_numpy(),
    'top1_pred': [PRIMARY_LABELS[i] for i in top1],
    'top1_prob': P_val[np.arange(len(P_val)), top1].round(3),
})
one_df['correct'] = one_df.true_label == one_df.top1_pred
one_df[one_df.true_label.isin(one_sample_classes)]\
    .to_csv(OUT_DIR / 'a2_efficientnet_gpu_one_sample_rows.csv', index=False)

# Copy to Drive + zip for download
drive_out = DRIVE_DIR / 'results_a2_efficientnet_gpu'
if drive_out.exists(): shutil.rmtree(drive_out)
shutil.copytree(OUT_DIR, drive_out)
shutil.make_archive(str(DRIVE_DIR / 'results_a2_efficientnet_gpu'), 'zip', OUT_DIR)
print('Saved artifacts to', OUT_DIR)
print('Mirrored to Drive  ', drive_out)
print('Zip for download   ', DRIVE_DIR / 'results_a2_efficientnet_gpu.zip')
print('\nFiles:'); [print('  ', p.name, f'{p.stat().st_size:,}B') for p in sorted(OUT_DIR.iterdir())]""")

# 9. Report-ready summary ─────────────────────────────────────────────────────
md(r"""## 9. Report-ready summary""")

code(r"""from IPython.display import display, Markdown
A1_AUC = 0.9429  # local A1 focal macro-AUC, for the A1↔A2 delta
delta = metrics_focal['auc'] - A1_AUC
display(Markdown(f'''
### A2 (GPU) — end-to-end fine-tuned EfficientNet

| Metric (focal val) | A2 (this) | A1 (frozen emb + logreg) | Δ |
|---|---|---|---|
| **Macro AUC** | **{metrics_focal['auc']:.4f}** | {A1_AUC:.4f} | {delta:+.4f} |
| Top-1 accuracy | {metrics_focal['top1']:.4f} | 0.7894 | — |
| Top-5 macro recall | {metrics_focal['top5']:.4f} | 0.8948 | — |

**Model:** `{CFG['backbone']}` (ImageNet-pretrained), fully unfrozen, fine-tuned on 224×224
log-mel-spectrograms (5 s @ 32 kHz, {CFG['n_mels']} mels). Multi-label BCE with per-class
`pos_weight`, mixup α={CFG['mixup_alpha']}, SpecAugment, AdamW + cosine, AMP, {CFG['epochs']} epochs.
Soundscape segments added to training at {CFG['sscape_weight']}× weight.

**Interpretation (for the report).** This is the assignment's *fine-tune / train-an-architecture*
branch implemented as a **genuine end-to-end fine-tune** — gradients flow through the whole network,
unlike the closed-form CORAL+LDA adapter in the local A2. {'A2 beats A1 here.' if delta>0 else
'A2 does **not** beat A1 here, which is the expected, honest outcome:'} BirdNET embeddings are
pretrained on millions of recordings and are near-linearly separable, so A1's frozen-embedding logreg
is a very strong baseline; Kumar et al. (2022) show fine-tuning under domain shift can tie or
underperform a frozen linear probe. A2 is nonetheless architecturally distinct from A1 (a spectrogram
CNN vs. a linear head on frozen features), which is what the brief's 2×2 contrast requires.

**Architecture (for the required NN diagram):**
`5 s audio → log-mel-spectrogram ({CFG['n_mels']}×T) → resize 224×224 → 3-channel →
EfficientNet ({CFG['backbone']}, pretrained, fine-tuned) → global pool → Linear({N_CLASSES}) →
sigmoid → multi-label probabilities`.
'''))""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"},
                   "accelerator": "GPU", "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}

out = Path(__file__).parent / "a2_efficientnet_colab.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, "with", len(cells), "cells")
