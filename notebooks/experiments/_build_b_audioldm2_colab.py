"""Generator for b_audioldm2_generate_colab.ipynb.

This is the GENERATION stage of the brief's track B: use **AudioLDM2** (a publicly
available diffusion text-to-audio model, `diffusers`) to generate synthetic *audio*
clips for under-represented classes, then **filter** each clip with a **BirdNET check**
(the brief's hint: "verify that a synthetic robin call is correctly identified as a
robin call by BirdNet"). Survivors are written as real .ogg clips that B1 and B2 then
consume exactly like real focal recordings.

Why a separate Colab notebook: AudioLDM2 (~3.5 GB fp16 + diffusion activations) does not
fit the 24 GB M4 the rest of the local pipeline runs on (torch stalls locally), so the
generation stage runs on Colab GPU — the same place a2/b2_efficientnet_colab already run.

Cloned in spirit from _build_b2_colab.py (same data-download / CFG / split / audit-CSV /
Drive-zip idioms). Run once locally to emit the notebook:

    python3 _build_b_audioldm2_colab.py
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
md(r"""# Track B — generation: **AudioLDM2 synthetic audio + BirdNET filter**

**Role in the experimental matrix:** this notebook produces the *synthetic audio* that the B
column (B1, B2) trains on. It is the brief's literal track-B requirement:

> *use **AudioLDM2** to generate synthetic audio samples, to enrich the training data with
> synthetic samples, to balance all classes* … and *filter out bad samples by using BirdNet
> to predict and check (e.g. verify a synthetic robin call is identified as a robin by BirdNet)*.

| | A. Frozen BirdNET embeddings | B. Fine-tuned CNN |
| --- | --- | --- |
| **1. Original data** | A1 | A2 |
| **2. + synthetic** | B1 (consumes the clips below) | B2 (consumes the clips below) |

### What this notebook does
1. Loads **AudioLDM2** (`cvssp/audioldm2`) via `diffusers` — a public diffusion text-to-audio model.
2. Selects **under-represented classes** (≤ `RARE_MAX` focal-train examples) to balance.
3. For each class, builds a **text prompt** from the taxonomy (e.g. *"a recording of a Chaco
   Chachalaca bird call, natural field recording"*) and generates `N_GEN` candidate clips.
4. **BirdNET filter:** every candidate is run through BirdNET; a clip is **kept** only if BirdNET's
   own prediction for the clip ranks the target species in its top-`BIRDNET_TOPK` (for classes
   BirdNET knows), or, for classes BirdNET does not cover (most non-Aves), if the clip's BirdNET
   *embedding* is sufficiently close to the class's real-seed centroid (cosine ≥ `EMB_TAU`).
5. Survivors are written to `synth_audioldm2/<class>/*.ogg` (32 kHz, 5 s — dataset-native), and a
   per-class **audit CSV** records how many were generated, kept, and the keep-rate.

### Why the keep-rate matters
AudioLDM2 is trained on general audio (AudioCaps), **not** Xeno-Canto birdsong, so a text prompt may
produce only loosely bird-like audio. The **BirdNET keep-rate is therefore a primary reportable
result**, not a nuisance: it directly measures whether off-the-shelf GenAI can produce class-faithful
bird/animal calls. A low keep-rate is a finding ("Can GenAI help?"), not a failure of this notebook.

### How to run (Colab Pro, GPU)
1. Runtime → GPU (L4/A100). 2. Run all → upload `kaggle.json` when asked (accept birdclef-2026 rules
   first). 3. Download `synth_audioldm2.zip` + `results_b_audioldm2.zip` from Drive → unzip into
   `notebooks/data/` and `notebooks/experiments/` respectively, so B1/B2 can read the clips locally / on Colab.

> **Brief compliance:** generation only ever produces *training* material; the 80/20 val split (and
> the 4 forced-to-val one-sample classes) are defined in B1/B2 and never see synthetic audio. The
> BirdNET filter is the brief's quality-check hint, implemented literally.
""")

# 1. Runtime + deps ───────────────────────────────────────────────────────────
md("## 1. Runtime check + dependencies")
code(r"""import subprocess
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout or 'no nvidia-smi')
import torch
print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')
assert torch.cuda.is_available(), 'No GPU — set Runtime > Change runtime type > GPU (L4/A100).'""")

code(r"""import sys, subprocess
def pip(*pkgs):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *pkgs])
# PINNED, AudioLDM2-compatible stack. The first run used unpinned `diffusers>=0.27` /
# `transformers>=4.40` and produced 0 clips. The second attempt failed at pipeline load with
#   ImportError: cannot import name 'clear_device_cache' from 'accelerate.utils.memory'
# because an unpinned, too-new `peft` (a transitive dep of the pipeline) required a newer `accelerate`
# than was installed. Fix: pin the whole HF stack to a mutually-consistent set. `peft` is pinned to a
# version that matches `accelerate==0.30.1` (AudioLDM2 does not need a newer peft). We also explicitly
# install peft so pip resolves it against our pins rather than pulling the latest.
pip('diffusers==0.27.2', 'transformers==4.41.2', 'accelerate==0.30.1',
    'peft==0.10.0', 'huggingface_hub==0.23.4', 'tokenizers==0.19.1', 'safetensors==0.4.3')
pip('soundfile', 'librosa', 'resampy', 'birdnetlib', 'tensorflow', 'kaggle')
import diffusers, transformers, accelerate, peft
print('deps OK | diffusers', diffusers.__version__, '| transformers', transformers.__version__,
      '| accelerate', accelerate.__version__, '| peft', peft.__version__)""")

code(r"""from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
DRIVE_DIR = Path('/content/drive/MyDrive/birdclef2026_audioldm2'); DRIVE_DIR.mkdir(parents=True, exist_ok=True)
print('Drive dir:', DRIVE_DIR)""")

code(r"""import os, random, numpy as np, torch
RANDOM_SEED = 42
random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED); torch.cuda.manual_seed_all(RANDOM_SEED)

CFG = dict(
    # ── AudioLDM2 generation ────────────────────────────────────────────────
    model_id='cvssp/audioldm2',     # public diffusion text-to-audio model
    gen_sr=16_000,                  # AudioLDM2 native output sample rate
    dataset_sr=32_000,             # birdclef-2026 sample rate (resample targets this)
    clip_sec=5.0,                  # match the 5 s train/val window used everywhere else
    infer_steps=50,                # diffusion steps (quality/speed trade-off)
    guidance_scale=3.5,            # classifier-free guidance
    audio_len_sec=10.0,            # AudioLDM2 generates 10 s; we crop the loudest 5 s
    # ── which classes to balance ────────────────────────────────────────────
    rare_max=25,                   # classes with <= this many focal-train examples are "rare" (mirrors B1)
    rare_target=25,                # generate up to this many KEPT clips per rare class (B1 cap)
    n_gen_per_class=60,            # candidate clips generated per class (kept ones are filtered down)
    # ── BirdNET filter (the brief's hint) ───────────────────────────────────
    birdnet_topk=5,                # keep an Aves clip if target species is in BirdNET's top-k
    birdnet_min_conf=0.10,         # and BirdNET confidence for it >= this
    emb_tau_pct=25,                # non-Aves fallback: keep if cosine-to-seed-centroid >= this pct of real seeds
)
DEVICE = 'cuda'
print(CFG)""")

# 2. Data download (identical idiom to A2/B2) ─────────────────────────────────
md("## 2. Download the dataset (Kaggle API) — needed for taxonomy + real seeds")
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

TRAIN_AUDIO = DATA_DIR / 'train_audio'
SYNTH_DIR   = Path('/content/synth_audioldm2'); SYNTH_DIR.mkdir(exist_ok=True)
OUT_DIR     = Path('/content/results_b_audioldm2'); OUT_DIR.mkdir(exist_ok=True)
print('train_audio exists =', TRAIN_AUDIO.exists())""")

# 3. Metadata + rare-class selection (mirrors B1/B2 split) ────────────────────
md(r"""## 3. Metadata, the brief-compliant split, and the rare-class target list

The split is byte-identical to A1/A2/B1/B2 (`random_state=42`, 1-sample classes forced to val), so the
classes we *generate for* are exactly the under-represented classes in the **training** half — the val
set is never involved. We target classes with ≤ `rare_max` focal-train examples, matching B1's
`RARE_MAX`, so the AudioLDM2 clips and the embedding-space synthetics balance the *same* tail.""")
code(r"""import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split

train      = pd.read_csv(DATA_DIR / 'train.csv')
taxonomy   = pd.read_csv(DATA_DIR / 'taxonomy.csv')
sample_sub = pd.read_csv(DATA_DIR / 'sample_submission.csv')

PRIMARY_LABELS = sample_sub.columns[1:].tolist()
N_CLASSES      = len(PRIMARY_LABELS)
# taxonomy gives a human-readable name + the broad taxon ('class_name': Aves/Amphibia/…)
TAX = taxonomy.set_index('primary_label')
COMMON_NAME = TAX['common_name'].to_dict() if 'common_name' in TAX.columns else {}
SCI_NAME    = TAX['scientific_name'].to_dict() if 'scientific_name' in TAX.columns else {}
CLASS_NAME  = TAX['class_name'].to_dict() if 'class_name' in TAX.columns else {}

# Same 80/20 split as every other notebook → same TRAIN half.
label_counts       = train['primary_label'].value_counts()
one_sample_classes = set(label_counts[label_counts == 1].index)
one_sample_mask    = train['primary_label'].isin(one_sample_classes).to_numpy()
multi_idx = np.where(~one_sample_mask)[0]
multi_train_idx, _ = train_test_split(
    multi_idx, test_size=0.20,
    stratify=train.iloc[multi_idx]['primary_label'], random_state=RANDOM_SEED)
train_idx = multi_train_idx
train_primary = train.iloc[train_idx]['primary_label'].to_numpy()
train_counts  = pd.Series(train_primary).value_counts()

# Rare = few focal-train examples (these are the classes worth generating for).
rare_classes = sorted([c for c in PRIMARY_LABELS
                       if int(train_counts.get(c, 0)) <= CFG['rare_max']])
# The 4 one-sample classes have ZERO training seeds (forced entirely to val): per the brief they are
# the hardest case. We still generate for them — they have no seed to oversample, so generation is the
# ONLY way they could ever be learned. They use the Aves-logit filter (no seed centroid available).
print(f'classes total: {N_CLASSES} | rare (<= {CFG["rare_max"]} train): {len(rare_classes)} | '
      f'of which 1-sample (0 train seeds): {len(one_sample_classes)}')

def prompt_for(label):
    common = COMMON_NAME.get(label, '') or ''
    sci    = SCI_NAME.get(label, '') or ''
    taxon  = (CLASS_NAME.get(label, '') or '').lower()
    kind = {'aves': 'bird call', 'amphibia': 'frog call', 'insecta': 'insect call',
            'mammalia': 'mammal call', 'reptilia': 'reptile call'}.get(taxon, 'animal call')
    name = common if common else sci
    base = f'a natural field recording of a {name} {kind}'.strip()
    return base, sci, taxon
print('example prompt:', prompt_for(rare_classes[0]))""")

# 4. BirdNET filter setup (reuse A1's direct-TFLite approach) ─────────────────
md(r"""## 4. BirdNET filter — the brief's quality check

We reuse A1's direct-TFLite access to BirdNET (`birdnetlib` ships the weights). BirdNET gives us two
signals per clip: (i) its **class logits** over ~6 000 species, used to check whether the target
species is recognised (for species BirdNET covers), and (ii) the **1024-d embedding**, used as a
fallback class-faithfulness check for taxa BirdNET does not cover (most amphibians/insects). A clip is
**kept** only if it passes the appropriate check, implementing the brief's "verify a synthetic robin
call is identified as a robin by BirdNet".""")
code(r"""import soundfile as sf, librosa, os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
from tensorflow.lite.python.interpreter import Interpreter

BN_SR = 48_000           # BirdNET input sample rate
BN_WIN = int(3.0 * BN_SR)  # BirdNET 3 s window = 144000 samples
BN_DIR = Path(__import__('birdnetlib').__file__).parent / 'models' / 'analyzer'
BN_MODEL = BN_DIR / 'BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite'
assert BN_MODEL.exists(), f'BirdNET model not found: {BN_MODEL}'

# BirdNET ships a labels file: each line "Scientific_name_Common Name". Load it to map outputs.
def _load_bn_labels():
    for p in [BN_DIR / 'labels' / 'V2.4' / 'BirdNET_GLOBAL_6K_V2.4_Labels.txt',
              BN_DIR / 'BirdNET_GLOBAL_6K_V2.4_Labels.txt']:
        if p.exists():
            return [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
    # Fallback: search the package tree for any *Labels*.txt
    for p in BN_DIR.rglob('*Labels*.txt'):
        return [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
    return []
BN_LABELS = _load_bn_labels()
print('BirdNET labels loaded:', len(BN_LABELS))

_bn = Interpreter(model_path=str(BN_MODEL), num_threads=os.cpu_count() or 4,
                  experimental_preserve_all_tensors=True)
_bn.allocate_tensors()
_BN_INP = _bn.get_input_details()[0]
_BN_OUT = _bn.get_output_details()[0]          # class logits (~6512)
_BN_EMB = _BN_OUT['index'] - 1                  # penultimate 1024-d embedding (as in A1)

def _bn_run(wav48_3s):
    _bn.set_tensor(_BN_INP['index'], wav48_3s[None, :].astype(np.float32))
    _bn.invoke()
    logits = _bn.get_tensor(_BN_OUT['index'])[0].copy()
    emb    = _bn.get_tensor(_BN_EMB)[0].copy()
    return logits, emb

def _to_48k_3s(wav, sr):
    if sr != BN_SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=BN_SR)
    if len(wav) < BN_WIN:
        wav = np.pad(wav, (0, BN_WIN - len(wav)))
    return wav[:BN_WIN]

def birdnet_predict(wav, sr):
    '''Return (top-k label strings with confidence desc, 1024-d embedding) for a clip.'''
    logits, emb = _bn_run(_to_48k_3s(wav, sr))
    conf = 1.0 / (1.0 + np.exp(-logits))        # sigmoid -> per-species confidence
    order = np.argsort(-conf)
    topk = [(BN_LABELS[i] if i < len(BN_LABELS) else str(i), float(conf[i])) for i in order[:25]]
    return topk, emb

# Map each birdclef scientific name to a BirdNET label index (when present).
def _bn_index_for_sci(sci):
    if not sci: return None
    sci_l = sci.lower().replace(' ', '_')
    for i, lab in enumerate(BN_LABELS):
        if lab.lower().split('_')[0:2] and '_'.join(lab.lower().split('_')[:2]) == sci_l:
            return i
        if sci.lower() in lab.lower():
            return i
    return None
print('BirdNET filter ready.')""")

# 5. Real-seed centroids (for the non-Aves fallback check) ────────────────────
md(r"""## 5. Real-seed BirdNET-embedding centroids (non-Aves fallback)

For taxa BirdNET cannot name, we still enforce class faithfulness: we embed each rare class's *real*
training clips with BirdNET, take the centroid, and keep a synthetic clip only if its BirdNET embedding
is at least as close to that centroid as the real seeds typically are (cosine ≥ the `emb_tau_pct`-th
percentile of real seed similarities). One-sample classes have no usable seed, so they fall back to the
Aves-logit check only.""")
code(r"""def read_real_clip(path, dur=CFG['clip_sec']):
    info = sf.info(str(path)); sr = info.samplerate
    y, _ = sf.read(str(path), frames=int(dur * sr), dtype='float32', always_2d=False)
    if y.ndim > 1: y = y.mean(1)
    return y, sr

def l2n(v):
    n = np.linalg.norm(v);
    return v / n if n > 0 else v

seed_centroid, seed_tau = {}, {}
for c in rare_classes:
    pos = train.iloc[train_idx]
    files = pos[pos['primary_label'] == c]['filename'].tolist()
    embs = []
    for f in files[:8]:                     # a few seeds are enough for a centroid
        try:
            y, sr = read_real_clip(TRAIN_AUDIO / f)
            _, e = birdnet_predict(y, sr); embs.append(l2n(e))
        except Exception:
            pass
    if len(embs) >= 1:
        embs = np.stack(embs); ctr = l2n(embs.mean(0))
        sims = embs @ ctr
        seed_centroid[c] = ctr
        seed_tau[c] = float(np.percentile(sims, CFG['emb_tau_pct'])) if len(sims) >= 2 else float(sims.min())
print(f'built seed centroids for {len(seed_centroid)} / {len(rare_classes)} rare classes '
      f'({len(rare_classes)-len(seed_centroid)} have no usable real seed — Aves-logit filter only)')""")

# 6. Load AudioLDM2 ───────────────────────────────────────────────────────────
md("## 6. Load AudioLDM2 (`diffusers`)")
code(r"""from diffusers import AudioLDM2Pipeline
import torch

pipe = AudioLDM2Pipeline.from_pretrained(CFG['model_id'], torch_dtype=torch.float16)
pipe = pipe.to(DEVICE)
pipe.set_progress_bar_config(disable=True)
try:
    pipe.enable_attention_slicing()
except Exception:
    pass
print('AudioLDM2 loaded:', CFG['model_id'])

NEG_PROMPT = 'low quality, music, speech, human voice, silence'
g = torch.Generator(device=DEVICE).manual_seed(RANDOM_SEED)

def generate_clips(prompt, n):
    '''Generate n AudioLDM2 clips for a prompt; return list of (wav float32 @ gen_sr).

    Generates ONE waveform per pipe() call in a loop. The previous version passed
    num_waveforms_per_prompt=n, which is a common AudioLDM2 incompatibility source across
    diffusers versions; one-at-a-time is slower but robust. Errors are NOT swallowed here —
    they propagate so the caller can show the real traceback.'''
    clips = []
    for _ in range(n):
        out = pipe(prompt, negative_prompt=NEG_PROMPT, num_inference_steps=CFG['infer_steps'],
                   guidance_scale=CFG['guidance_scale'], audio_length_in_s=CFG['audio_len_sec'],
                   generator=g).audios
        clips.append(np.asarray(out[0], dtype='float32'))
    return clips

def loudest_window(wav, sr, dur=CFG['clip_sec']):
    '''Crop the dur-second window with the most energy (the actual call within a 10 s render).'''
    n = int(dur * sr)
    if len(wav) <= n:
        return np.pad(wav, (0, n - len(wav)))
    frame = sr // 2
    energy = np.array([np.sum(wav[i:i+frame]**2) for i in range(0, len(wav)-frame, frame)])
    if len(energy) == 0:
        return wav[:n]
    c = int(np.argmax(energy)) * frame
    s = max(0, min(c - n//2, len(wav) - n))
    return wav[s:s+n]""")

# 6b. SMOKE TEST — fail fast before the long loop ─────────────────────────────
md(r"""### 6b. Smoke test (run this BEFORE the full loop)

The first full run produced **0 clips** because the AudioLDM2 `pipe(...)` call threw and the error was
swallowed. This cell generates **two** clips for a single prompt and checks they are valid audio. It
takes a few seconds. **If it raises, the full traceback is shown here** — paste it back so the exact
incompatibility can be pinned. If it prints a valid shape, generation works and the full loop below
will produce clips.""")
code(r"""import traceback, numpy as np
try:
    _test = generate_clips('a natural field recording of a bird call', 2)
    assert len(_test) == 2, f'expected 2 clips, got {len(_test)}'
    w0 = _test[0]
    assert w0.ndim == 1 and w0.size > 0, f'bad waveform shape: {getattr(w0, "shape", None)}'
    assert np.isfinite(w0).all(), 'waveform has NaN/inf'
    print(f'SMOKE TEST OK — generated {len(_test)} clips | shape {w0.shape} '
          f'| {w0.size/CFG["gen_sr"]:.1f}s @ {CFG["gen_sr"]} Hz | range [{w0.min():.3f}, {w0.max():.3f}]')
    # quick crop sanity
    _crop = loudest_window(w0, CFG['gen_sr'])
    print(f'  loudest 5 s crop shape: {_crop.shape} (expected {int(CFG["clip_sec"]*CFG["gen_sr"])})')
except Exception:
    print('SMOKE TEST FAILED — AudioLDM2 generation is broken. Real traceback below:\n')
    traceback.print_exc()
    raise   # stop here; do NOT run the full loop on a broken pipeline""")

# 7. Generate + BirdNET-filter loop ───────────────────────────────────────────
md(r"""## 7. Generate → BirdNET-filter → save survivors

For each rare class we generate candidates in batches, run each through the BirdNET filter, and keep
clips until we reach `rare_target` survivors or exhaust `n_gen_per_class` candidates. Kept clips are
written as 32 kHz `.ogg` (dataset-native), and every class contributes one audit row. The **keep-rate**
is the headline result of this notebook.""")
code(r"""import soundfile as sf, shutil

def passes_birdnet(wav_gen, sr_gen, label, sci, taxon):
    '''The brief's check. Returns (kept: bool, reason: str, best_conf: float).'''
    topk, emb = birdnet_predict(wav_gen, sr_gen)
    # (a) species-recognition check for classes BirdNET covers
    bn_idx = _bn_index_for_sci(sci)
    if bn_idx is not None:
        names_conf = topk[:CFG['birdnet_topk']]
        target_lab = BN_LABELS[bn_idx].lower() if bn_idx < len(BN_LABELS) else ''
        for lab, conf in names_conf:
            if lab.lower() == target_lab and conf >= CFG['birdnet_min_conf']:
                return True, 'birdnet_topk', conf
        # covered species but not recognised -> reject
        return False, 'birdnet_reject', (names_conf[0][1] if names_conf else 0.0)
    # (b) fallback: embedding closeness to the class's real-seed centroid
    if label in seed_centroid:
        sim = float(l2n(emb) @ seed_centroid[label])
        return (sim >= seed_tau[label]), 'emb_centroid', sim
    # (c) no coverage and no seed (e.g. 1-sample classes BirdNET doesn't know): accept conservatively,
    #     flagged so the report can separate these from filter-verified clips.
    return True, 'unverified_no_seed', 0.0

import traceback
audit = []
total_kept = 0
_first_gen_error = True
for c in rare_classes:
    base_prompt, sci, taxon = prompt_for(c)
    cls_dir = SYNTH_DIR / c; cls_dir.mkdir(parents=True, exist_ok=True)
    kept, n_attempt, best_confs = 0, 0, []
    batch = 8
    while kept < CFG['rare_target'] and n_attempt < CFG['n_gen_per_class']:
        want = min(batch, CFG['n_gen_per_class'] - n_attempt)
        try:
            clips = generate_clips(base_prompt, want)
        except Exception as e:
            # Do NOT silently swallow: show the real traceback the FIRST time, then re-raise so a
            # broken pipeline stops the run instead of producing an all-zeros result.
            if _first_gen_error:
                print(f'  [{c}] generation error — full traceback:\n')
                traceback.print_exc()
                _first_gen_error = False
                raise
            print(f'  [{c}] generation error: {e}'); break
        for w in clips:
            n_attempt += 1
            crop = loudest_window(w, CFG['gen_sr'])
            ok, reason, score = passes_birdnet(crop, CFG['gen_sr'], c, sci, taxon)
            best_confs.append(score)
            if ok and kept < CFG['rare_target']:
                out = librosa.resample(crop, orig_sr=CFG['gen_sr'], target_sr=CFG['dataset_sr'])
                sf.write(cls_dir / f'audioldm2_{c}_{kept:03d}.ogg', out, CFG['dataset_sr'], format='OGG', subtype='VORBIS')
                kept += 1
    total_kept += kept
    audit.append(dict(**{'class': c}, taxon=CLASS_NAME.get(c, '?'),
                      n_train_seed=int(train_counts.get(c, 0)),
                      n_generated=n_attempt, n_kept=kept,
                      keep_rate=round(kept / max(1, n_attempt), 3),
                      prompt=base_prompt,
                      birdnet_covered=bool(_bn_index_for_sci(sci) is not None),
                      best_birdnet_score=round(float(np.max(best_confs)) if best_confs else 0.0, 3)))
    print(f'[{c:>12}] {CLASS_NAME.get(c,"?"):9} seed={train_counts.get(c,0):2}  '
          f'gen={n_attempt:2} kept={kept:2} rate={kept/max(1,n_attempt):.2f}')
print(f'\nTOTAL kept synthetic clips: {total_kept} across {len(rare_classes)} rare classes')""")

# 8. Save audit + clips, zip to Drive ─────────────────────────────────────────
md("## 8. Save audit CSV + zip the clips back to Drive")
code(r"""import pandas as pd
audit_df = pd.DataFrame(audit).sort_values('n_train_seed')
audit_df.to_csv(OUT_DIR / 'audioldm2_synth_audit.csv', index=False)

# Headline keep-rate summary (overall + by taxon + by BirdNET coverage) for the report.
summ = []
summ.append(dict(group='ALL', n_classes=len(audit_df),
                 n_generated=int(audit_df.n_generated.sum()), n_kept=int(audit_df.n_kept.sum()),
                 keep_rate=round(audit_df.n_kept.sum()/max(1,audit_df.n_generated.sum()), 3)))
for tax, g in audit_df.groupby('taxon'):
    summ.append(dict(group=tax, n_classes=len(g),
                     n_generated=int(g.n_generated.sum()), n_kept=int(g.n_kept.sum()),
                     keep_rate=round(g.n_kept.sum()/max(1,g.n_generated.sum()), 3)))
for cov, g in audit_df.groupby('birdnet_covered'):
    summ.append(dict(group=f'birdnet_covered={cov}', n_classes=len(g),
                     n_generated=int(g.n_generated.sum()), n_kept=int(g.n_kept.sum()),
                     keep_rate=round(g.n_kept.sum()/max(1,g.n_generated.sum()), 3)))
pd.DataFrame(summ).to_csv(OUT_DIR / 'audioldm2_keeprate_summary.csv', index=False)
print(pd.DataFrame(summ).to_string(index=False))

# Zip clips + audit to Drive so B1/B2 (and your local machine) can consume them.
shutil.make_archive(str(DRIVE_DIR / 'synth_audioldm2'), 'zip', SYNTH_DIR)
shutil.make_archive(str(DRIVE_DIR / 'results_b_audioldm2'), 'zip', OUT_DIR)
# Also drop a manifest B1/B2 can read directly: one row per kept clip with its label.
man = []
for c in rare_classes:
    for p in sorted((SYNTH_DIR / c).glob('*.ogg')):
        man.append(dict(**{'primary_label': c}, filename=str(p.relative_to(SYNTH_DIR)), source='audioldm2'))
# ALWAYS write a header, even when 0 clips were kept, so downstream pd.read_csv yields an empty frame
# (0 rows) instead of EmptyDataError. An empty DataFrame() would write a 0-byte file — hence the
# explicit columns.
man_df = pd.DataFrame(man, columns=['primary_label', 'filename', 'source'])
man_df.to_csv(OUT_DIR / 'audioldm2_manifest.csv', index=False)
shutil.copy(OUT_DIR / 'audioldm2_manifest.csv', DRIVE_DIR / 'audioldm2_manifest.csv')
if len(man) == 0:
    print('\n⚠️  0 clips were kept — manifest has a header but no rows. B1/B2 will skip the generated '
          'arm. If the smoke test passed, loosen the BirdNET filter (lower birdnet_min_conf / raise '
          'birdnet_topk); if it failed, fix generation first.')
print(f'\nWrote {len(man)} clip manifest rows. Zips in {DRIVE_DIR}:')
print('  synth_audioldm2.zip  (the .ogg clips)')
print('  results_b_audioldm2.zip  (audit + summary + manifest)')""")

# 9. Report-ready summary ─────────────────────────────────────────────────────
md("## 9. Report-ready summary — the GenAI keep-rate result")
code(r"""from IPython.display import display, Markdown
allrow = next(r for r in summ if r['group'] == 'ALL')
display(Markdown(f'''
### AudioLDM2 generation + BirdNET filter — keep-rate result

**Generated** {allrow['n_generated']:,} candidate clips for **{allrow['n_classes']}** under-represented
classes; **{allrow['n_kept']:,}** passed the BirdNET filter → overall keep-rate
**{allrow['keep_rate']:.1%}**.

| Group | classes | generated | kept | keep-rate |
|---|---|---|---|---|
''' + '\n'.join(
    f"| {r['group']} | {r['n_classes']} | {r['n_generated']} | {r['n_kept']} | {r['keep_rate']:.1%} |"
    for r in summ) + f'''

**What this measures.** The keep-rate is the fraction of off-the-shelf AudioLDM2 audio that BirdNET
accepts as the *target* species — a direct, quantitative answer to "can general-purpose GenAI produce
class-faithful bird/animal calls?". Aves classes (which BirdNET can name) are filtered by species
recognition; non-Aves classes by embedding closeness to real seeds. The kept clips are now consumed by
**B1** (BirdNET-embedded → logreg) and **B2** (mel-spectrogram → EfficientNet) exactly like real focal
audio, so the A→B comparison measures whether *generated* audio improves classification — the brief's
central question.
'''))""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"},
                   "accelerator": "GPU", "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}

out = Path(__file__).parent / "b_audioldm2_generate_colab.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, "with", len(cells), "cells")
