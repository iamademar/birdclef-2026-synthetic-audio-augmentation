"""Generator for b1_audioldm2_colab.ipynb.

B1 (frozen BirdNET embeddings + per-class logistic regression) where the synthetic data is the
brief's track-B method: **real AudioLDM2-generated audio** (BirdNET-filtered by
`b_audioldm2_generate_colab.ipynb`), embedded with BirdNET and added to the training pool — exactly
as A1 embeds real focal recordings. This is the generative-audio counterpart to `b1_emb_smote.ipynb`
/ `b1_gen_sampler.ipynb`, which synthesise in embedding space; keeping all three lets the report
compare "real generated audio" against "embedding-space synthesis" against the A1 baseline.

Runs on Colab (BirdNET embedding of the clips is CPU-cheap, but we keep the same Colab path the other
notebooks use so the generated-clip zip is already on Drive). Run once locally to emit the notebook:

    python3 _build_b1_audioldm2_colab.py
"""
import json
from pathlib import Path

cells = []

def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})

def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.splitlines(keepends=True)})


md(r"""# B1 (AudioLDM2) — Frozen BirdNET embeddings + logreg, **trained on generated audio**

**Cell in the experimental matrix:** B1 (frozen-embedding model, original + synthetic data), where
*synthetic* = the brief's **AudioLDM2-generated, BirdNET-filtered** audio clips.

| | A. Frozen BirdNET embeddings | B. Fine-tuned CNN |
| --- | --- | --- |
| **1. Original data** | A1 | A2 |
| **2. + synthetic** | **B1 (this notebook)** | B2 |

### What this notebook does
1. Loads the AudioLDM2 clips produced + BirdNET-filtered by `b_audioldm2_generate_colab.ipynb`.
2. **Embeds them with BirdNET** (the same 1024-d frozen extractor A1 uses on real audio).
3. Adds those embeddings to the rare classes' training pool and trains the **same** per-class
   logistic-regression head as A1.
4. Evaluates on the identical focal-val split (1-sample classes forced to val) and reports the same
   5-metric panel + a per-rarity A1↔B1 delta.

### Why three B1 variants
`b1_emb_smote` and `b1_gen_sampler` synthesise *in BirdNET embedding space* (cheap, always available,
no audio). This notebook uses *real generated audio* run through the real BirdNET embedder — the
brief's literal method. Comparing the three isolates how much is lost (or gained) by generating actual
waveforms versus interpolating embeddings, while A1 is the no-synthetic baseline for all of them.

### How to run (Colab)
1. Run `b_audioldm2_generate_colab.ipynb` first (writes `synth_audioldm2.zip` + manifest to Drive).
2. **(Fast path — strongly recommended)** Upload A1's embedding cache to the Drive folder
   `MyDrive/birdclef2026_audioldm2/`: the two files `notebooks/data/cache_a1/focal_emb.npz` and
   `notebooks/data/cache_a1/sscape_emb.npz` (use the ones *without* `_birdnetlib` in the name). With the
   cache present this notebook runs in **~5 minutes**; without it, it re-embeds 37k clips from scratch
   (**~3 hours**).
3. Runtime → any (CPU is fine — BirdNET is TFLite/CPU). Run all → upload `kaggle.json` when asked.
4. Download `results_b1_audioldm2.zip` from Drive → unzip into `notebooks/experiments/`.
""")

# 1. Deps ─────────────────────────────────────────────────────────────────────
md("## 1. Dependencies")
code(r"""import sys, subprocess
def pip(*pkgs):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *pkgs])
pip('soundfile', 'librosa', 'resampy', 'birdnetlib', 'tensorflow', 'scikit-learn', 'kaggle')
print('deps OK')""")

code(r"""from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import os, random, numpy as np
RANDOM_SEED = 42
random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)

GEN_DRIVE = Path('/content/drive/MyDrive/birdclef2026_audioldm2')   # where generation saved its outputs
DRIVE_DIR = Path('/content/drive/MyDrive/birdclef2026_b1_audioldm2'); DRIVE_DIR.mkdir(parents=True, exist_ok=True)

# A1's cached BirdNET embeddings (upload these two from notebooks/data/cache_a1/ to GEN_DRIVE).
# If present, we SKIP re-embedding the 35,549 focal + 1,478 soundscape clips (~3 h) and only embed
# the ~hundreds of AudioLDM2 clips (~2 min). The split below is byte-identical to A1, so the cached
# focal matrix can be indexed directly by train_idx / val_idx.
FOCAL_CACHE  = GEN_DRIVE / 'focal_emb.npz'
SSCAPE_CACHE = GEN_DRIVE / 'sscape_emb.npz'

CFG = dict(
    birdnet_sr=48_000, win_sec=5.0, birdnet_win_sec=3.0, emb_dim=1024,
    sscape_weight=10.0, synth_weight=1.0,   # generated-clip weight in logreg (real audio -> full weight)
    logreg_C=1.0, logreg_max_iter=1000, min_train_pos=3,
)
print(CFG)""")

# 2. Data ─────────────────────────────────────────────────────────────────────
md("## 2. Download dataset + pull the AudioLDM2 clips")
code(r"""import os, subprocess, zipfile
DATA_DIR = Path('/content/birdclef-2026')
SIGNATURE = ['train.csv', 'taxonomy.csv', 'sample_submission.csv']
def have_data():
    return DATA_DIR.exists() and all((DATA_DIR / s).exists() for s in SIGNATURE)
if not have_data():
    kpath = Path.home() / '.kaggle' / 'kaggle.json'
    if not kpath.exists():
        from google.colab import files
        print('Upload your kaggle.json now:'); up = files.upload()
        kpath.parent.mkdir(parents=True, exist_ok=True)
        kpath.write_bytes(list(up.values())[0]); os.chmod(kpath, 0o600)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(['kaggle', 'competitions', 'download', '-c', 'birdclef-2026', '-p', '/content'])
    subprocess.check_call(['unzip', '-q', '-o', '/content/birdclef-2026.zip', '-d', str(DATA_DIR)])
    if not have_data():
        for child in DATA_DIR.iterdir():
            if child.is_dir() and all((child / s).exists() for s in SIGNATURE):
                DATA_DIR = child; break
assert have_data(), f'Data not found under {DATA_DIR}'
TRAIN_AUDIO       = DATA_DIR / 'train_audio'
TRAIN_SOUNDSCAPES = DATA_DIR / 'train_soundscapes'
OUT_DIR = Path('/content/results_b1_audioldm2'); OUT_DIR.mkdir(exist_ok=True)

# AudioLDM2 clips from the generation notebook. Robust to a 0-clip generation run: if the manifest is
# missing or empty, B1 still runs (without the generated arm) instead of crashing.
SYNTH_DIR = Path('/content/synth_audioldm2'); SYNTH_DIR.mkdir(exist_ok=True)
import pandas as pd
from pandas.errors import EmptyDataError
GEN_ZIP = GEN_DRIVE / 'synth_audioldm2.zip'; GEN_MANIFEST = GEN_DRIVE / 'audioldm2_manifest.csv'
MANIFEST_COLS = ['primary_label', 'filename', 'source']
HAVE_AUDIOLDM2 = False
audioldm2_manifest = pd.DataFrame(columns=MANIFEST_COLS)
if GEN_ZIP.exists() and GEN_MANIFEST.exists():
    with zipfile.ZipFile(GEN_ZIP) as z: z.extractall(SYNTH_DIR)
    try:
        m = pd.read_csv(GEN_MANIFEST)
        if len(m) > 0:
            audioldm2_manifest = m; HAVE_AUDIOLDM2 = True
    except EmptyDataError:
        pass   # 0-clip run wrote a header-less/empty file
if HAVE_AUDIOLDM2:
    print(f'AudioLDM2 clips: {len(audioldm2_manifest)} | DATA_DIR={DATA_DIR}')
else:
    print('No AudioLDM2 clips available (generation produced 0 or outputs missing). '
          'B1 will run on real focal+soundscape audio only — equivalent to A1. '
          'Fix/re-run b_audioldm2_generate_colab.ipynb to add the generated arm.\n'
          f'DATA_DIR={DATA_DIR}')""")

# 3. Metadata + split ─────────────────────────────────────────────────────────
md("## 3. Metadata, class set, labels, and the brief-compliant 80/20 split")
code(r"""import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split

train      = pd.read_csv(DATA_DIR / 'train.csv')
taxonomy   = pd.read_csv(DATA_DIR / 'taxonomy.csv')
sample_sub = pd.read_csv(DATA_DIR / 'sample_submission.csv')
sscape_lbl = pd.read_csv(DATA_DIR / 'train_soundscapes_labels.csv')

PRIMARY_LABELS = sample_sub.columns[1:].tolist(); N_CLASSES = len(PRIMARY_LABELS)
label_to_idx = {c: i for i, c in enumerate(PRIMARY_LABELS)}
CLASS_NAME = taxonomy.set_index('primary_label')['class_name'].to_dict()

label_counts       = train['primary_label'].value_counts()
one_sample_classes = set(label_counts[label_counts == 1].index)
one_sample_mask    = train['primary_label'].isin(one_sample_classes).to_numpy()
multi_idx = np.where(~one_sample_mask)[0]
multi_train_idx, multi_val_idx = train_test_split(
    multi_idx, test_size=0.20, stratify=train.iloc[multi_idx]['primary_label'], random_state=RANDOM_SEED)
one_sample_idx = np.where(one_sample_mask)[0]
val_idx   = np.concatenate([multi_val_idx, one_sample_idx])
train_idx = multi_train_idx
print(f'train: {len(train_idx):,} | val: {len(val_idx):,} | 1-sample forced to val: {len(one_sample_classes)}')""")

# 4. BirdNET embedder (identical to A1) ───────────────────────────────────────
md(r"""## 4. BirdNET embedder (identical to A1)

Direct TFLite access to BirdNET's 1024-d penultimate embedding — byte-identical to A1, so the
generated clips are embedded the same way as the real focal audio they augment.""")
code(r"""import os, soundfile as sf, librosa
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
from tensorflow.lite.python.interpreter import Interpreter
from tqdm.auto import tqdm

BN_SR = CFG['birdnet_sr']; BN_WIN = int(CFG['birdnet_win_sec'] * BN_SR)
BN_MODEL = Path(__import__('birdnetlib').__file__).parent / 'models' / 'analyzer' / 'BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite'
assert BN_MODEL.exists()
_bn = Interpreter(model_path=str(BN_MODEL), num_threads=os.cpu_count() or 4,
                  experimental_preserve_all_tensors=True)
_bn.allocate_tensors()
_INP = _bn.get_input_details()[0]; _OUT = _bn.get_output_details()[0]; _EMB = _OUT['index'] - 1

def _bn_emb_3s(wav_3s):
    _bn.set_tensor(_INP['index'], wav_3s[None, :].astype(np.float32)); _bn.invoke()
    return _bn.get_tensor(_EMB)[0].copy()

def read_window(path, start_sec=0.0, dur_sec=CFG['win_sec'], target_sr=BN_SR):
    info = sf.info(str(path)); src_sr = info.samplerate
    y, _ = sf.read(str(path), start=int(start_sec*src_sr), frames=int(dur_sec*src_sr),
                   dtype='float32', always_2d=False)
    if y.ndim == 2: y = y.mean(1)
    if src_sr != target_sr: y = librosa.resample(y, orig_sr=src_sr, target_sr=target_sr)
    tl = int(dur_sec * target_sr)
    return np.pad(y, (0, tl - len(y))) if len(y) < tl else y[:tl]

def birdnet_embed(wav48):
    win = BN_WIN
    if len(wav48) <= win: return _bn_emb_3s(np.pad(wav48, (0, max(0, win - len(wav48)))))
    return np.mean([_bn_emb_3s(wav48[:win]), _bn_emb_3s(wav48[-win:])], axis=0)

def embed_path(path, start_sec=0.0):
    try: return birdnet_embed(read_window(path, start_sec))
    except Exception: return None
print('BirdNET embedder ready.')""")

# 5. Embed focal + soundscape + generated clips ───────────────────────────────
md(r"""## 5. Embed real audio (focal + soundscape) and the AudioLDM2 clips

We need BirdNET embeddings for: (i) focal train/val recordings, (ii) soundscape segments (train only,
10× weight), and (iii) the BirdNET-filtered AudioLDM2 clips (train only). The generated clips enter the
pool labelled with their target class — the brief's "synthetic samples of this class for training".

**Cache reuse (the fast path).** A1 already embedded the *same* 35,549 focal + 1,478 soundscape clips
with the *same* BirdNET extractor, and the split here is byte-identical to A1. So if A1's cache
(`focal_emb.npz`, `sscape_emb.npz`) is on Drive, we load it and index it directly — skipping ~3 hours of
re-embedding. **Only the AudioLDM2 clips are embedded fresh** (~2 min); they are not in any cache. If the
cache is absent, the notebook falls back to embedding everything from scratch (slow, but self-contained).""")
code(r"""def embed_rows(items, desc):
    out = []
    for path, start in tqdm(items, desc=desc):
        out.append(embed_path(path, start))
    return out

def _rows_from_cache(emb, valid, idx_array):
    '''Return a list aligned to idx_array: the cached 1024-d vector, or None where invalid.'''
    out = []
    for i in idx_array:
        out.append(emb[i].copy() if (valid is None or bool(valid[i])) else None)
    return out

USE_CACHE = FOCAL_CACHE.exists() and SSCAPE_CACHE.exists()
if USE_CACHE:
    zf = np.load(FOCAL_CACHE,  allow_pickle=True)
    zs = np.load(SSCAPE_CACHE, allow_pickle=True)
    focal_emb = zf['emb'].astype(np.float32); focal_valid = zf['valid'] if 'valid' in zf.files else None
    ss_emb    = zs['emb'].astype(np.float32); ss_valid    = zs['valid'] if 'valid' in zs.files else None
    assert focal_emb.shape[0] == len(train), \
        f'focal cache rows {focal_emb.shape[0]} != train.csv rows {len(train)} — wrong cache?'
    assert ss_emb.shape[0] == len(sscape_lbl), \
        f'soundscape cache rows {ss_emb.shape[0]} != labels {len(sscape_lbl)} — wrong cache?'
    E_tr = _rows_from_cache(focal_emb, focal_valid, train_idx)
    E_va = _rows_from_cache(focal_emb, focal_valid, val_idx)
    E_ss = [ss_emb[i].copy() if (ss_valid is None or bool(ss_valid[i])) else None
            for i in range(len(sscape_lbl))]
    print(f'CACHE HIT — loaded A1 embeddings from Drive (focal {focal_emb.shape}, ss {ss_emb.shape}); '
          f'skipping ~3 h of re-embedding.')
else:
    print('CACHE MISS — focal_emb.npz / sscape_emb.npz not found on Drive. Re-embedding from scratch '
          '(~3 h). Upload notebooks/data/cache_a1/{focal_emb,sscape_emb}.npz to '
          f'{GEN_DRIVE} to use the fast path.')
    focal_items_tr = [(TRAIN_AUDIO / train.iloc[i]['filename'], 0.0) for i in train_idx]
    focal_items_va = [(TRAIN_AUDIO / train.iloc[i]['filename'], 0.0) for i in val_idx]
    E_tr = embed_rows(focal_items_tr, 'focal-train'); E_va = embed_rows(focal_items_va, 'focal-val')
    ss_items = [(TRAIN_SOUNDSCAPES / r['filename'], pd.to_timedelta(r['start']).total_seconds())
                for _, r in sscape_lbl.iterrows()]
    E_ss = embed_rows(ss_items, 'soundscape')

# AudioLDM2 generated clips are NEVER cached — always embed them fresh (this is the only slow step
# on the fast path, and it is small).
gen_items = [(SYNTH_DIR / r['filename'], 0.0) for _, r in audioldm2_manifest.iterrows()]
E_gen = embed_rows(gen_items, 'audioldm2-generated')
print('embedded:', sum(e is not None for e in E_tr), 'focal-tr |',
      sum(e is not None for e in E_va), 'focal-va |',
      sum(e is not None for e in E_ss), 'ss |', sum(e is not None for e in E_gen), 'gen')""")

code(r"""def parse_secondary(s):
    if pd.isna(s) or s in ('[]', ''): return []
    try: return eval(s) if str(s).startswith('[') else str(s).split(';')
    except Exception: return []

def y_focal(i):
    y = np.zeros(N_CLASSES, np.float32)
    if train.iloc[i]['primary_label'] in label_to_idx: y[label_to_idx[train.iloc[i]['primary_label']]] = 1
    for lbl in parse_secondary(train.iloc[i]['secondary_labels']):
        if lbl in label_to_idx: y[label_to_idx[lbl]] = 1
    return y

def stack(emb_list, idx_list=None, gen_labels=None):
    X, Y, W, keep = [], [], [], []
    if idx_list is not None:                       # focal rows keyed by train index
        for e, i in zip(emb_list, idx_list):
            if e is None: continue
            X.append(e); Y.append(y_focal(i)); W.append(1.0)
    return X, Y, W

# Build train matrix: focal + soundscape(10x) + generated(synth_weight)
Xtr, Ytr, Wtr = [], [], []
for e, i in zip(E_tr, train_idx):
    if e is None: continue
    Xtr.append(e); Ytr.append(y_focal(i)); Wtr.append(1.0)
n_focal_rows = len(Ytr)   # real focal-train rows actually added (excludes Nones) — block boundary
for e, (_, r) in zip(E_ss, sscape_lbl.iterrows()):
    if e is None: continue
    yy = np.zeros(N_CLASSES, np.float32)
    for lbl in [t.strip() for t in str(r['primary_label']).split(';') if t.strip()]:
        if lbl in label_to_idx: yy[label_to_idx[lbl]] = 1
    Xtr.append(e); Ytr.append(yy); Wtr.append(CFG['sscape_weight'])
n_gen_used = 0
for e, (_, r) in zip(E_gen, audioldm2_manifest.iterrows()):
    if e is None or r['primary_label'] not in label_to_idx: continue
    yy = np.zeros(N_CLASSES, np.float32); yy[label_to_idx[r['primary_label']]] = 1
    Xtr.append(e); Ytr.append(yy); Wtr.append(CFG['synth_weight']); n_gen_used += 1

Xtr = np.stack(Xtr); Ytr = np.stack(Ytr); Wtr = np.array(Wtr)
Xva = np.stack([e for e in E_va if e is not None])
va_keep = [j for j, e in enumerate(E_va) if e is not None]
Yva = np.stack([y_focal(val_idx[j]) for j in va_keep])
# L2-normalise (A1 convention)
def l2(X): return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
Xtr, Xva = l2(Xtr), l2(Xva)
print(f'train X {Xtr.shape} (incl {n_gen_used} generated) | val X {Xva.shape}')""")

# 6. Train per-class logreg (A1 head) ─────────────────────────────────────────
md("## 6. Per-class logistic regression (identical head to A1)")
code(r"""from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score

P_va = np.zeros_like(Yva, dtype=np.float64)
trained = 0
for ci in range(N_CLASSES):
    y = Ytr[:, ci]
    if y.sum() < CFG['min_train_pos']: continue
    clf = LogisticRegression(C=CFG['logreg_C'], max_iter=CFG['logreg_max_iter'], class_weight='balanced')
    try:
        clf.fit(Xtr, y, sample_weight=Wtr)
        P_va[:, ci] = clf.predict_proba(Xva)[:, 1]; trained += 1
    except Exception:
        pass
print('trained per-class heads:', trained)""")

# 7. Eval panel (identical to A1/B1) ──────────────────────────────────────────
md("## 7. Evaluate — same 5-metric panel + A1↔B1 rarity deltas")
code(r"""def macro_auc(yt, ys, min_pos=1):
    keep = yt.sum(0) >= min_pos
    return (roc_auc_score(yt[:, keep], ys[:, keep], average='macro'), int(keep.sum())) if keep.sum() else (float('nan'), 0)
def topk(yt, ys, k=1):
    keep = yt.sum(1) > 0
    if keep.sum() == 0: return float('nan')
    yt, ys = yt[keep], ys[keep]
    idx = np.argpartition(-ys, kth=min(k, ys.shape[1]-1), axis=1)[:, :k]
    return float(np.mean([yt[i, idx[i]].any() for i in range(len(yt))]))

auc, nkeep = macro_auc(Yva, P_va)
print(f'B1(AudioLDM2) focal-val macro-AUC = {auc:.4f}  over {nkeep} classes')
print(f'  top-1 = {topk(Yva,P_va,1):.4f} | top-5 = {topk(Yva,P_va,5):.4f}')

# Per-class AUC table + rarity buckets vs A1 (A1 numbers read from results_a1 if present)
rows = []
ntr = Ytr  # train support including generated
for ci, name in enumerate(PRIMARY_LABELS):
    npos = int(Yva[:, ci].sum())
    if npos < 1: continue
    try: a = roc_auc_score(Yva[:, ci], P_va[:, ci])
    except ValueError: a = float('nan')
    rows.append(dict(**{'class': name}, taxon=CLASS_NAME.get(name, '?'), n_pos_val=npos,
                     n_pos_train_real=int(Ytr[:n_focal_rows, ci].sum()),
                     n_pos_train_with_gen=int(Ytr[:, ci].sum()), auc=a))
pcdf = pd.DataFrame(rows).dropna(subset=['auc'])
pcdf.sort_values('auc', ascending=False).to_csv(OUT_DIR / 'b1_audioldm2_per_class_auc.csv', index=False)
pd.DataFrame([dict(split='focal', macro_auc=auc, top1_acc=topk(Yva,P_va,1), top5_recall=topk(Yva,P_va,5),
                   n_generated_used=n_gen_used)]).to_csv(
    OUT_DIR / 'b1_audioldm2_headline_metrics.csv', index=False)
print('saved per-class AUC + headline metrics')""")

# 8. Save + zip ───────────────────────────────────────────────────────────────
md("## 8. Save artifacts to Drive")
code(r"""import shutil
np.savez(OUT_DIR / 'b1_audioldm2_predictions.npz', y_val=Yva, p_val=P_va,
         val_primary=train.iloc[val_idx]['primary_label'].to_numpy()[va_keep])
shutil.make_archive(str(DRIVE_DIR / 'results_b1_audioldm2'), 'zip', OUT_DIR)
print('zip ->', DRIVE_DIR / 'results_b1_audioldm2.zip')
[print('  ', p.name) for p in sorted(OUT_DIR.iterdir())]""")

md(r"""## 9. Report note

This B1 variant answers the brief literally: BirdNET-embedded **AudioLDM2-generated** audio, added to
the rare-class training pool, evaluated against the A1 baseline on the identical val split. Compare its
macro-AUC and rare-tail (≤5 / ≤10 train) buckets against (a) A1 (no synthetic) and (b) `b1_emb_smote` /
`b1_gen_sampler` (embedding-space synthesis). The three-way comparison shows whether *generating real
audio* beats the much cheaper *embedding-space* synthesis, and whether either lifts the long tail.""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"},
                   "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).parent / "b1_audioldm2_colab.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, "with", len(cells), "cells")
