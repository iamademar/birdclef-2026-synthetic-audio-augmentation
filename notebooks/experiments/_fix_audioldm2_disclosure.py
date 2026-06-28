"""One-shot corrector: fix the inaccurate AudioLDM2 disclosure in the embedding-space B notebooks.

The original disclosure claimed *AudioLM2* (and conflated it with AudioLDM2), asserting "no public
weights / no pip package". The brief names **AudioLDM2**, which IS public and pip-installable
(`diffusers`). The honest, accurate reason these notebooks use embedding-space synthesis instead is
purely hardware: AudioLDM2 exceeds the 24 GB M4 memory budget locally. Generation is now actually
done — on Colab — in `b_audioldm2_generate_colab.ipynb`, and consumed by `b1_audioldm2_colab.ipynb` /
the updated `b2_efficientnet_colab.ipynb`. These embedding-space notebooks are kept as a *second,
scalable synthetic method* for comparison, not as the substitute-of-last-resort they were framed as.

Run once: python3 _fix_audioldm2_disclosure.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent

# The corrected disclosure paragraph (single string; we re-split to a source line-array on write).
NEW_DISCLOSURE = (
    "**Synthetic-data method — accurate disclosure.** The brief asks for **AudioLDM2** to generate "
    "synthetic *audio*. AudioLDM2 is a publicly available diffusion text-to-audio model "
    "(`diffusers`); the only reason it is not run *here* is that it exceeds the 24 GB memory budget "
    "of the local M4, where the frozen-embedding pipeline runs. The real AudioLDM2 generation is "
    "therefore done on Colab in `b_audioldm2_generate_colab.ipynb` (clips are BirdNET-filtered per "
    "the brief's hint) and consumed by `b1_audioldm2_colab.ipynb` and `b2_efficientnet_colab.ipynb`. "
    "**This notebook keeps a second, cheaper synthetic method** — classical embedding-space synthesis "
    "in BirdNET's 1024-d space — as a scalable comparator: it manufactures rare-class training "
    "examples directly in the representation the downstream model consumes, runs in seconds in pure "
    "numpy, and removes audio-codec/re-embedding noise as a confound in the A1↔B1 comparison. The "
    "report compares this against the real AudioLDM2-generated-audio variant."
)

# The B2 adapter notebooks carry a SECOND, differently-worded disclosure.
NEW_DISCLOSURE_B2 = (
    "**Synthetic-data method — accurate disclosure (same method as B1).** The brief asks for "
    "**AudioLDM2** to generate synthetic audio. AudioLDM2 is publicly available and pip-installable "
    "(`diffusers`); it simply exceeds the 24 GB memory budget of the local M4, so the real AudioLDM2 "
    "generation is run on Colab in `b_audioldm2_generate_colab.ipynb` (BirdNET-filtered per the "
    "brief's hint). This notebook instead uses the same classical embedding-space synthetic "
    "oversampling as B1 — a fully-reproducible, scalable comparator. The classifier is A2's "
    "fine-tuned head, byte-identical to the A2 notebook; the *only* change vs A2 is the "
    "synthetic-enriched training pool, isolating the synthetic-data × fine-tuning interaction."
)

# Markers used to locate the OLD disclosure paragraphs inside the markdown cell.
OLD_VARIANTS = [
    # (start marker, end marker, replacement)
    ("**AudioLM2 substitution", "confound in the A1↔B1 comparison.", NEW_DISCLOSURE),
    ("**AudioLDM2 substitution", "confound in the A1↔B1 comparison.", NEW_DISCLOSURE),
    ("**AudioLM2 substitution — honest disclosure (same as B1)",
     "isolating the synthetic-data × fine-tuning interaction.", NEW_DISCLOSURE_B2),
    ("**AudioLDM2 substitution — honest disclosure (same as B1)",
     "isolating the synthetic-data × fine-tuning interaction.", NEW_DISCLOSURE_B2),
]

def fix_markdown_cell(text):
    did = False
    for start, end, repl in OLD_VARIANTS:
        i = text.find(start)
        if i == -1:
            continue
        j = text.find(end, i)
        if j == -1:
            continue
        text = text[:i] + repl + text[j + len(end):]
        did = True
    return text, did

def fix_code_cell(text):
    # Stray reference inside the one-sample-rows print string.
    if "AudioLM2 synthetic data" in text:
        return text.replace("AudioLM2 synthetic data", "AudioLDM2 synthetic data"), True
    return text, False

TARGETS = ["b1_emb_smote.ipynb", "b1_gen_sampler.ipynb",
           "b2_gen_adapter.ipynb", "b2_smote_adapter.ipynb"]

for fname in TARGETS:
    path = HERE / fname
    nb = json.loads(path.read_text())
    changed = 0
    for cell in nb["cells"]:
        text = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            new, did = fix_markdown_cell(text)
        else:
            new, did = fix_code_cell(text)
        # Catch any remaining bare "AudioLM2" -> "AudioLDM2" in either cell type.
        if "AudioLM2" in new:
            new = new.replace("AudioLM2", "AudioLDM2"); did = True
        if did and new != text:
            cell["source"] = new.splitlines(keepends=True)
            changed += 1
        # Also scrub stored cell OUTPUTS (saved execution results can carry the stray term).
        for out in cell.get("outputs", []):
            for key in ("text",):
                if key in out and isinstance(out[key], list):
                    joined = "".join(out[key])
                    if "AudioLM2" in joined:
                        out[key] = joined.replace("AudioLM2", "AudioLDM2").splitlines(keepends=True)
                        changed += 1
            data = out.get("data", {})
            for mime, val in list(data.items()):
                if isinstance(val, list):
                    joined = "".join(val)
                    if "AudioLM2" in joined:
                        data[mime] = joined.replace("AudioLM2", "AudioLDM2").splitlines(keepends=True)
                        changed += 1
                elif isinstance(val, str) and "AudioLM2" in val:
                    data[mime] = val.replace("AudioLM2", "AudioLDM2")
                    changed += 1
    path.write_text(json.dumps(nb, indent=1))
    # Verify no stray "AudioLM2" survives.
    leftover = "AudioLM2" in path.read_text()
    print(f"{fname}: {changed} cell(s) fixed | stray 'AudioLM2' remaining: {leftover}")

print("done")
