# GitHub repository metadata

Paste-ready values for the GitHub "Create a new repository" form and the repo's
**About** panel. These are optimised for both **SEO** (Google / GitHub search) and **GEO**
(Generative Engine Optimization — being cited by AI answer engines such as ChatGPT,
Perplexity, and Google AI Overviews). The guiding principles: front-load the searched entity
(*BirdCLEF-2026*), name concrete entities (*BirdNET*, *EfficientNet*, *AudioLDM 2*), and state
the actual result (*0.955 macro-AUC*) so the text is quotable on its own.

---

## Repository name

```
birdclef-2026-synthetic-audio-augmentation
```

## Description (About field)

Primary — recommended (≈300 chars, entity- and result-rich):

```
Can generative AI improve rare-species bioacoustic classification? A controlled 2×2 study on Kaggle BirdCLEF-2026 comparing frozen BirdNET embeddings vs. a fine-tuned EfficientNet, with and without AudioLDM 2 synthetic audio. Synthetic augmentation lifts the long tail, reaching 0.955 macro-AUC.
```

Shorter alternative (if you prefer a tighter line):

```
2×2 study on BirdCLEF-2026: does AudioLDM 2 synthetic audio + BirdNET/EfficientNet improve long-tailed bird-call classification? Best model 0.955 macro-AUC; gains concentrate in rare species.
```

## Website (About → website field)

```
https://www.ademartutor.com/research/generative-ai-bioacoustics-rare-species/
```

Pointing the repo's website field at the interactive explainer reinforces the link between
your site and the repo (good for both SEO and GEO entity association).

## Topics (About → topics)

Add all of these — GitHub search and Google both index topics heavily:

```
bioacoustics
audio-classification
birdclef
birdnet
audioldm2
generative-ai
data-augmentation
synthetic-data
transfer-learning
imbalanced-data
diffusion-models
deep-learning
kaggle
pytorch
```

---

## Why these choices (SEO + GEO rationale)

- **Name front-loads `birdclef-2026`** — the one term here with real, recurring search
  volume; BirdCLEF is an annual competition people and AI engines actively look up.
- **Description leads with the question and the result**, not "this repo…". Self-contained,
  factual sentences are what generative engines extract and cite verbatim.
- **Concrete entities** (BirdNET, EfficientNet, AudioLDM 2, macro-AUC) make the repo
  matchable for those specific queries and citable as a source on those topics.
- **Topics** cover the broader discovery terms the name can't hold, widening the surface area
  for both keyword search and AI retrieval.
- **Website field → interactive explainer** ties the GitHub entity to your domain, helping
  search and AI engines associate the two as one body of work.

> Note: the local folder has been renamed to match this repository name. If you create the
> GitHub repo via the web UI, just paste the values above. If you use the CLI:
>
> ```
> gh repo create birdclef-2026-synthetic-audio-augmentation --public \
>   --description "Can generative AI improve rare-species bioacoustic classification? A controlled 2×2 study on Kaggle BirdCLEF-2026 comparing frozen BirdNET embeddings vs. a fine-tuned EfficientNet, with and without AudioLDM 2 synthetic audio. Synthetic augmentation lifts the long tail, reaching 0.955 macro-AUC." \
>   --homepage "https://www.ademartutor.com/research/generative-ai-bioacoustics-rare-species/"
> ```
> Topics can then be set with: `gh repo edit --add-topic bioacoustics,audio-classification,birdclef,birdnet,audioldm2,generative-ai,data-augmentation,synthetic-data,transfer-learning,imbalanced-data,diffusion-models,deep-learning,kaggle,pytorch`
