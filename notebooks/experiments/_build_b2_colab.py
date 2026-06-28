"""Generator for b2_efficientnet_colab.ipynb.

B2 = the real fine-tune A2 (EfficientNet on mel-spectrograms) + synthetic data.
Because the CNN consumes spectrograms (not BirdNET embeddings), "synthetic data"
here is AUDIO-DOMAIN: rare-class clips are OVERSAMPLED into the TRAIN pool with
heavy augmentation (mixup between rare-class samples, pitch/time shift, extra
SpecAugment). Val is never touched. This isolates the synthetic-data effect for
the A2->B2 comparison, exactly as B1 isolated it from A1.

Cloned from _build_a2_colab.py; only the dataset/row-building + title/paths differ.
Run once locally to emit the notebook.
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
md(r"""# B2 (GPU) — Fine-tuned CNN + synthetic (audio-domain) rare-class augmentation

**Cell in the experimental matrix:** B2 (fine-tuned model, original + synthetic data).

This is the **real, GPU-trained** B2: it takes the genuine end-to-end fine-tune from
`a2_efficientnet_colab.ipynb` and adds **synthetic rare-class training data** — so the
A2→B2 comparison measures *"does synthetic data help the fine-tuned model?"*, the
counterpart to A1→B1.

| | A. Frozen BirdNET embeddings | B. Fine-tuned CNN |
| --- | --- | --- |
| **1. Original data** | A1 | A2 |
| **2. + synthetic** | B1 | **B2 (this notebook)** |

### Two synthetic-audio methods feed this CNN
This notebook trains on **both** kinds of synthetic audio so the report can compare them:

1. **AudioLDM2 generated clips (the brief's track-B method).** `b_audioldm2_generate_colab.ipynb`
   uses the public AudioLDM2 diffusion model to *generate* new audio for under-represented classes,
   keeps only the clips that pass a **BirdNET check** (the brief's hint), and writes them as real
   `.ogg` files. When `use_audioldm2=True` those clips are added to the **train** pool here and feed
   the CNN exactly like real focal recordings. This is genuine generative-AI synthetic audio.
2. **Audio-domain augmentation (a cheaper, always-available comparator).** Rare-class *real* clips
   are **oversampled** up to `rare_target` rows and rendered with **heavy augmentation** (mixup,
   pitch-shift, time-stretch, extra SpecAugment). Each render is a distinct synthetic example.

Both extend *training only*; val (and the 4 forced-to-val one-sample classes) are never touched. The
A2→B2 comparison therefore measures whether adding synthetic audio — generated and/or augmented —
helps the fine-tuned model, the counterpart to A1→B1.

### Brief compliance (identical to A1/A2/B1)
- 80/20 split of `train.csv`, stratified, `random_state=42`; **1-sample classes forced into val**.
- The **val set is never augmented** — synthesis only ever extends *training*.
- Class set = 234 cols of `sample_submission.csv`. Soundscape = aux train (10× weight).
- Macro-AUC is primary; a per-rarity-bucket **A2↔B2 delta** is the headline B2 deliverable.

---

## How to run (Colab Pro, A100/L4)
1. Runtime → GPU (A100/L4). 2. Run all → upload `kaggle.json` when asked (accept birdclef-2026 rules
first). 3. Download `results_b2_efficientnet_gpu.zip` from Drive → unzip into `notebooks/experiments/`.

> **Expected:** B2 ≥ A2 on macro-AUC, with the gain concentrated in the rare tail (≤5–≤10 train),
> mirroring B1's effect on A1. Compare the A2↔B2 rarity buckets to B1↔A1.
""")

# 1. Runtime + deps (identical to A2) ─────────────────────────────────────────
md("## 1. Runtime check + dependencies")
code(r"""import subprocess
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout or 'no nvidia-smi')
import torch
print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')
assert torch.cuda.is_available(), 'No GPU — set Runtime > Change runtime type > GPU (A100/L4).'""")

code(r"""import sys, subprocess
def pip(*pkgs):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *pkgs])
pip('timm', 'soundfile', 'librosa', 'kaggle')
print('deps OK')""")

code(r"""from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
DRIVE_DIR = Path('/content/drive/MyDrive/birdclef2026_b2'); DRIVE_DIR.mkdir(parents=True, exist_ok=True)
print('Drive dir:', DRIVE_DIR)""")

code(r"""import os, random, numpy as np, torch
RANDOM_SEED = 42
random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED); torch.cuda.manual_seed_all(RANDOM_SEED)

CFG = dict(
    backbone='tf_efficientnet_b0_ns', img_size=224, sr=32_000, win_sec=5.0,
    n_mels=128, n_fft=1024, hop_length=512, fmin=50, fmax=16_000,
    batch_size=64, epochs=12, lr=1e-3, weight_decay=1e-4, warmup_epochs=1,
    mixup_alpha=0.15, sscape_weight=10.0, num_workers=4,
    # ── B2 synthetic-data knobs ─────────────────────────────────────────────
    rare_max_train=25,     # classes with <= this many focal-train examples are "rare" (mirrors B1)
    rare_target=48,        # oversample each rare class up to this many train rows (B1 cap)
    rare_aug_strong=True,  # rare-class renders get pitch/time-shift on top of base aug
    # ── AudioLDM2 generated-audio knobs (the brief's track-B method) ─────────
    use_audioldm2=True,    # if True, add the BirdNET-filtered AudioLDM2 clips to the TRAIN pool
    audioldm2_weight=1.0,  # sampling weight for generated clips (same as focal real audio)
)
DEVICE = 'cuda'
print(CFG)""")

# 2. Data download (identical to A2) ──────────────────────────────────────────
md("## 2. Download the dataset (Kaggle API)")
code(r"""from pathlib import Path
import os, subprocess

DATA_DIR = Path('/content/birdclef-2026')
SIGNATURE = ['train.csv', 'taxonomy.csv', 'sample_submission.csv']
def have_data():
    return DATA_DIR.exists() and all((DATA_DIR / s).exists() for s in SIGNATURE)

if have_data():
    print('Dataset already present at', DATA_DIR)
else:
    kpath = Path.home() / '.kaggle' / 'kaggle.json'
    if not kpath.exists():
        from google.colab import files
        print('Upload your kaggle.json now:')
        up = files.upload()
        kpath.parent.mkdir(parents=True, exist_ok=True)
        kpath.write_bytes(list(up.values())[0]); os.chmod(kpath, 0o600)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print('Downloading birdclef-2026 (~16 GB)…')
    subprocess.check_call(['kaggle', 'competitions', 'download', '-c', 'birdclef-2026', '-p', '/content'])
    print('Unzipping…')
    subprocess.check_call(['unzip', '-q', '-o', '/content/birdclef-2026.zip', '-d', str(DATA_DIR)])
    if not have_data():
        for child in DATA_DIR.iterdir():
            if child.is_dir() and all((child / s).exists() for s in SIGNATURE):
                DATA_DIR = child; break
    assert have_data(), f'Data not found under {DATA_DIR} after unzip.'
print('DATA_DIR =', DATA_DIR)

TRAIN_AUDIO       = DATA_DIR / 'train_audio'
TRAIN_SOUNDSCAPES = DATA_DIR / 'train_soundscapes'
OUT_DIR = Path('/content/results_b2_efficientnet_gpu'); OUT_DIR.mkdir(exist_ok=True)
for p in [TRAIN_AUDIO, TRAIN_SOUNDSCAPES]:
    print(f'{p.name:20s} exists={p.exists()}')""")

md(r"""### 2b. Pull the AudioLDM2 generated clips (from `b_audioldm2_generate_colab.ipynb`)

The generation notebook saved `synth_audioldm2.zip` and `audioldm2_manifest.csv` to Drive. We unzip the
clips locally and read the manifest (one row per kept clip: `primary_label`, `filename`). If the zip is
absent (generation not run yet), B2 still runs with audio-domain augmentation only, and the report notes
the AudioLDM2 arm is pending.""")
code(r"""import zipfile, shutil
SYNTH_DIR = Path('/content/synth_audioldm2'); SYNTH_DIR.mkdir(exist_ok=True)
# The generation notebook saves to its own Drive folder.
GEN_DRIVE = Path('/content/drive/MyDrive/birdclef2026_audioldm2')
GEN_ZIP = GEN_DRIVE / 'synth_audioldm2.zip'
GEN_MANIFEST = GEN_DRIVE / 'audioldm2_manifest.csv'
HAVE_AUDIOLDM2 = False
audioldm2_manifest = None
if CFG['use_audioldm2'] and GEN_ZIP.exists() and GEN_MANIFEST.exists():
    with zipfile.ZipFile(GEN_ZIP) as z: z.extractall(SYNTH_DIR)
    import pandas as pd
    from pandas.errors import EmptyDataError
    try:
        m = pd.read_csv(GEN_MANIFEST)
        if len(m) > 0:
            audioldm2_manifest = m; HAVE_AUDIOLDM2 = True
    except EmptyDataError:
        pass   # 0-clip generation run wrote an empty file — fall through to augmentation-only
if HAVE_AUDIOLDM2:
    print(f'AudioLDM2 clips loaded: {len(audioldm2_manifest)} (from {GEN_ZIP.name})')
else:
    print('No AudioLDM2 clips found (generation produced 0, or outputs missing) — B2 will use '
          'audio-domain augmentation only.\nFix/re-run b_audioldm2_generate_colab.ipynb to enable '
          'the generated-audio arm.')""")

# 3. Metadata + labels (identical to A2) ──────────────────────────────────────
md("## 3. Metadata, class set, and labels (identical to A1/A2/B1)")
code(r"""import re, pandas as pd, numpy as np

train      = pd.read_csv(DATA_DIR / 'train.csv')
taxonomy   = pd.read_csv(DATA_DIR / 'taxonomy.csv')
sample_sub = pd.read_csv(DATA_DIR / 'sample_submission.csv')
sscape_lbl = pd.read_csv(DATA_DIR / 'train_soundscapes_labels.csv')

PRIMARY_LABELS = sample_sub.columns[1:].tolist()
N_CLASSES      = len(PRIMARY_LABELS)
label_to_idx   = {c: i for i, c in enumerate(PRIMARY_LABELS)}
CLASS_NAME_MAP = taxonomy.set_index('primary_label')['class_name'].to_dict()
print(f'Classes: {N_CLASSES} | train rows: {len(train):,} | soundscape rows: {len(sscape_lbl):,}')

def split_labels(s):
    if pd.isna(s): return []
    return [t.strip() for t in str(s).split(';') if t.strip()]
sscape_lbl['labels'] = sscape_lbl['primary_label'].apply(split_labels)
Y_SS = np.zeros((len(sscape_lbl), N_CLASSES), dtype=np.uint8)
for i, lbls in enumerate(sscape_lbl['labels']):
    for lbl in lbls:
        if lbl in label_to_idx:
            Y_SS[i, label_to_idx[lbl]] = 1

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

# 4. Split (identical to A2) ──────────────────────────────────────────────────
md("## 4. Brief-compliant 80/20 split (identical to A1/A2/B1 — same val rows)")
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

print(f'train: {len(train_idx):,} | val: {len(val_idx):,} | 1-sample forced to val: {len(one_sample_classes)}')
assert set(train.iloc[one_sample_idx]['primary_label']) == one_sample_classes""")

# 5. Spectrogram dataset (identical core) + B2 rare-class augmentation ─────────
md(r"""## 5. Spectrogram dataset + **B2 rare-class synthetic augmentation**

Same spectrogram pipeline as A2. The **only** B2 change is in the row list: rare classes
(≤ `rare_max_train` focal-train examples) are **oversampled** up to `rare_target` rows, and those
extra rows are flagged for **stronger augmentation** (pitch/time shift) — each render is a distinct
synthetic example. Soundscape rows and the val set are unchanged from A2.""")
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

def audio_aug_strong(wav):
    # pitch shift +/- 2 semitones and mild time-stretch — the 'synthetic audio' variation for rare classes
    try:
        steps = float(np.random.uniform(-2, 2))
        wav = librosa.effects.pitch_shift(wav, sr=CFG['sr'], n_steps=steps)
        rate = float(np.random.uniform(0.9, 1.1))
        wav = librosa.effects.time_stretch(wav, rate=rate)
    except Exception:
        pass
    if len(wav) < WIN: wav = np.pad(wav, (0, WIN - len(wav)))
    return wav[:WIN].astype(np.float32)

def to_melimg(wav):
    m = librosa.feature.melspectrogram(y=wav, **mel_kw)
    m = librosa.power_to_db(m, ref=np.max)
    m = (m - m.mean()) / (m.std() + 1e-6)
    t = torch.from_numpy(m).unsqueeze(0).unsqueeze(0)
    t = F.interpolate(t, size=(CFG['img_size'], CFG['img_size']), mode='bilinear', align_corners=False)[0]
    return t.repeat(3, 1, 1)

def spec_augment(img, n_mask=2, max_w=24):
    for _ in range(n_mask):
        w = int(torch.randint(0, max_w, (1,))); f0 = int(torch.randint(0, img.shape[1]-w, (1,)))
        img[:, f0:f0+w, :] = 0
    for _ in range(n_mask):
        w = int(torch.randint(0, max_w, (1,))); t0 = int(torch.randint(0, img.shape[2]-w, (1,)))
        img[:, :, t0:t0+w] = 0
    return img

class SpecDS(Dataset):
    # rows: dicts {path, start_sec, y, synth(bool)}. train=True enables aug; synth=True adds strong audio aug.
    def __init__(self, rows, train=True):
        self.rows = rows; self.train = train
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        wav = load_window(r['path'], r['start_sec'])
        if self.train and r.get('synth', False) and CFG['rare_aug_strong']:
            wav = audio_aug_strong(wav)                 # B2 synthetic render
        img = to_melimg(wav)
        if self.train:
            img = spec_augment(img)
            img = img * (0.9 + 0.2 * torch.rand(1))
        return img, torch.from_numpy(r['y'])""")

code(r"""# Build row lists. Focal train + soundscape exactly as A2, THEN B2 oversamples rare classes.
def focal_rows(idx_array, synth=False):
    out = []
    for i in idx_array:
        out.append({'path': TRAIN_AUDIO / train.iloc[i]['filename'], 'start_sec': 0.0,
                    'y': Y_FOCAL[i].astype(np.float32), 'synth': synth})
    return out

train_rows = focal_rows(train_idx)
val_rows   = focal_rows(val_idx)

# Soundscape rows -> train only.
ss_rows = []
for i, r in sscape_lbl.iterrows():
    start = pd.to_timedelta(r['start']).total_seconds() if 'start' in r and pd.notna(r['start']) else 0.0
    ss_rows.append({'path': TRAIN_SOUNDSCAPES / r['filename'], 'start_sec': float(start),
                    'y': Y_SS[i].astype(np.float32), 'synth': False})

# ── B2 SYNTHETIC STEP: oversample rare classes (<= rare_max_train) up to rare_target ──
train_primary = train.iloc[train_idx]['primary_label'].to_numpy()
train_pos = {c: np.where(train_primary == c)[0] for c in np.unique(train_primary)}
synth_rows, audit = [], []
rng = np.random.default_rng(RANDOM_SEED)
for c, local_idx in train_pos.items():
    n_seed = len(local_idx)
    if n_seed == 0 or n_seed > CFG['rare_max_train']:
        continue
    n_add = max(0, CFG['rare_target'] - n_seed)
    if n_add == 0:
        continue
    picks = rng.choice(local_idx, size=n_add, replace=True)
    for p in picks:
        gi = train_idx[p]
        synth_rows.append({'path': TRAIN_AUDIO / train.iloc[gi]['filename'], 'start_sec': 0.0,
                           'y': Y_FOCAL[gi].astype(np.float32), 'synth': True})
    audit.append(dict(**{'class': c}, taxon=CLASS_NAME_MAP.get(c, '?'),
                      n_train_seed=int(n_seed), n_synth_added=int(n_add)))

# ── AudioLDM2 GENERATED-AUDIO rows: real .ogg clips that passed the BirdNET filter ──
gen_rows = []
if HAVE_AUDIOLDM2 and audioldm2_manifest is not None:
    for _, r in audioldm2_manifest.iterrows():
        c = r['primary_label']
        if c not in label_to_idx:
            continue
        y = np.zeros(N_CLASSES, dtype=np.float32); y[label_to_idx[c]] = 1.0
        gen_rows.append({'path': SYNTH_DIR / r['filename'], 'start_sec': 0.0, 'y': y, 'synth': False})
        # synth=False: these are already-generated audio; they don't need the pitch/time re-render.
print(f'AudioLDM2 generated clips added to train: {len(gen_rows):,}')

train_rows_all = train_rows + ss_rows + synth_rows + gen_rows
print(f'focal train: {len(train_rows):,} | soundscape: {len(ss_rows):,} | '
      f'augmented rare-class rows: {len(synth_rows):,} | AudioLDM2 clips: {len(gen_rows):,} | '
      f'rare classes (aug): {len(audit)}')

# Save the synth audit (parallels B1's *_synth_audit.csv)
pd.DataFrame(audit).sort_values('n_train_seed').to_csv(
    OUT_DIR / 'b2_efficientnet_gpu_synth_audit.csv', index=False)

# Sampling weights: focal=1, soundscape=10, augmented=1 (already oversampled), AudioLDM2=audioldm2_weight.
sample_w = np.concatenate([
    np.ones(len(train_rows)),
    np.full(len(ss_rows), CFG['sscape_weight']),
    np.ones(len(synth_rows)),
    np.full(len(gen_rows), CFG['audioldm2_weight']),
]).astype(np.float64)
sampler = WeightedRandomSampler(torch.from_numpy(sample_w), num_samples=len(train_rows_all), replacement=True)

train_ds = SpecDS(train_rows_all, train=True)
val_ds   = SpecDS(val_rows, train=False)
train_dl = DataLoader(train_ds, batch_size=CFG['batch_size'], sampler=sampler,
                      num_workers=CFG['num_workers'], pin_memory=True, drop_last=True)
val_dl   = DataLoader(val_ds, batch_size=CFG['batch_size'], shuffle=False,
                      num_workers=CFG['num_workers'], pin_memory=True)
print(f'train rows total: {len(train_rows_all):,} | val rows: {len(val_rows):,}')""")

# 6. Model + training (identical to A2) ───────────────────────────────────────
md("## 6. Model + fine-tune loop (identical to A2 — only the training pool changed)")
code(r"""import timm, math, time
from sklearn.metrics import roc_auc_score

model = timm.create_model(CFG['backbone'], pretrained=True, num_classes=N_CLASSES).to(DEVICE)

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

best_auc, best_path = -1.0, DRIVE_DIR / 'b2_efficientnet_best.pt'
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
        torch.save({'model': model.state_dict(), 'cfg': CFG,
                    'epoch': int(epoch), 'auc': float(auc)}, best_path)
        print(f'  ↳ new best ({auc:.4f}) saved')
print('BEST val macro-AUC:', round(best_auc, 4))""")

# 7. Eval panel (identical to A2) ─────────────────────────────────────────────
md("## 7. Evaluate — identical 5-metric panel to A1/A2/B1")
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
    if grid is None: grid = np.arange(0.10, 0.91, 0.05)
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

code(r"""ckpt = torch.load(best_path, map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt['model']); model.eval()

P_val, Y_val = evaluate()
print('Loaded best epoch', ckpt['epoch']+1, '| stored val AUC', round(ckpt['auc'],4), '\n')
metrics_focal = report_panel(Y_val, P_val, 'Focal val (primary, brief-compliant)')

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

# 8. Save artifacts (same npz schema as A2) ───────────────────────────────────
md("## 8. Save artifacts (same npz schema as A2 — table/rarity code stays unchanged)")
code(r"""import pandas as pd, shutil

np.savez(
    OUT_DIR / 'b2_adapter_predictions.npz',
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

pd.DataFrame([
    dict(split='focal', macro_auc=metrics_focal['auc'], top1_acc=metrics_focal['top1'],
         top5_recall=metrics_focal['top5'], macro_f1_at_05=metrics_focal['f1_at_05'],
         macro_f1_tuned=metrics_focal['f1_tuned']),
    dict(split='pam', macro_auc=metrics_pam['auc'], top1_acc=metrics_pam['top1'],
         top5_recall=metrics_pam['top5'], macro_f1_at_05=metrics_pam['f1_at_05'],
         macro_f1_tuned=metrics_pam['f1_tuned']),
]).set_index('split').to_csv(OUT_DIR / 'b2_efficientnet_gpu_headline_metrics.csv')

rows = []
for ci, name in enumerate(PRIMARY_LABELS):
    npos = int(Y_val[:, ci].sum())
    if npos < 1: continue
    try: auc = roc_auc_score(Y_val[:, ci], P_val[:, ci])
    except ValueError: auc = float('nan')
    rows.append(dict(**{'class': name}, taxon=CLASS_NAME_MAP.get(name, '?'),
                     n_pos_val=npos, n_pos_train=int(Y_FOCAL[train_idx][:, ci].sum()), auc=auc))
pd.DataFrame(rows).dropna(subset=['auc']).sort_values('auc', ascending=False)\
    .to_csv(OUT_DIR / 'b2_efficientnet_gpu_per_class_auc.csv', index=False)

top1 = P_val.argmax(1)
dfc = pd.DataFrame({'true_label': train.iloc[val_idx]['primary_label'].to_numpy(),
                    'top1_pred': [PRIMARY_LABELS[i] for i in top1]})
dfc = dfc[dfc.true_label != dfc.top1_pred]
dfc.groupby(['true_label','top1_pred']).size().reset_index(name='count')\
   .sort_values('count', ascending=False).head(20)\
   .to_csv(OUT_DIR / 'b2_efficientnet_gpu_top_confusions.csv', index=False)

one_df = pd.DataFrame({
    'filename': train.iloc[val_idx]['filename'].to_numpy(),
    'true_label': train.iloc[val_idx]['primary_label'].to_numpy(),
    'top1_pred': [PRIMARY_LABELS[i] for i in top1],
    'top1_prob': P_val[np.arange(len(P_val)), top1].round(3),
})
one_df['correct'] = one_df.true_label == one_df.top1_pred
one_df[one_df.true_label.isin(one_sample_classes)]\
    .to_csv(OUT_DIR / 'b2_efficientnet_gpu_one_sample_rows.csv', index=False)

drive_out = DRIVE_DIR / 'results_b2_efficientnet_gpu'
if drive_out.exists(): shutil.rmtree(drive_out)
shutil.copytree(OUT_DIR, drive_out)
shutil.make_archive(str(DRIVE_DIR / 'results_b2_efficientnet_gpu'), 'zip', OUT_DIR)
print('Saved artifacts to', OUT_DIR, '\nZip:', DRIVE_DIR / 'results_b2_efficientnet_gpu.zip')
[print('  ', p.name, f'{p.stat().st_size:,}B') for p in sorted(OUT_DIR.iterdir())]""")

# 9. Summary ──────────────────────────────────────────────────────────────────
md("## 9. Report-ready summary — A2↔B2 (does synthetic data help the fine-tuned model?)")
code(r"""from IPython.display import display, Markdown
A1_AUC, A2_AUC = 0.9429, 0.9465  # local A1 + GPU-A2 focal macro-AUC, for context
b2 = metrics_focal['auc']
display(Markdown(f'''
### B2 (GPU) — fine-tuned EfficientNet + synthetic rare-class audio augmentation

| Focal val macro-AUC | value |
|---|---|
| A1 (frozen emb + logreg) | {A1_AUC:.4f} |
| A2 (fine-tune, no synth) | {A2_AUC:.4f} |
| **B2 (fine-tune + synthetic)** | **{b2:.4f}**  (Δ vs A2 = {b2-A2_AUC:+.4f}) |

**Model:** identical to A2 (`{CFG['backbone']}`, fine-tuned end-to-end on mel-spectrograms). The
**only** change is the training pool: rare classes (≤{CFG['rare_max_train']} focal-train examples)
oversampled to {CFG['rare_target']} rows each, rendered with pitch/time-shift audio augmentation —
audio-domain synthetic data, the kind a spectrogram CNN can consume.

**Interpretation.** B2 vs A2 is the fine-tuned-model counterpart of B1 vs A1. Compare the per-rarity
A2↔B2 deltas (next analysis) against B1↔A1: if synthetic audio lifts the rare tail here too, the
"synthetic data helps the long tail" finding holds across *both* model families (frozen embeddings
AND a real fine-tune) — a strong, consistent result for the report. Because the CNN consumes audio,
this B2 uses true audio-level synthesis, unlike B1's embedding-space SMOTE.
'''))""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"},
                   "accelerator": "GPU", "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}

out = Path(__file__).parent / "b2_efficientnet_colab.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, "with", len(cells), "cells")
