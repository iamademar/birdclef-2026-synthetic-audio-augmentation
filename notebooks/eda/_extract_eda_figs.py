"""One-off: extract embedded PNG figures from birdclef_2026_eda.ipynb into report/figures/.

The EDA notebook stores its matplotlib plots as base64 image/png cell outputs. This decodes the ones
used in the report's Data & Exploratory Analysis section (§4) and writes them as PNG files.

Run once: python3 notebooks/eda/_extract_eda_figs.py
"""
import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent          # notebooks/eda
ROOT = HERE.parent.parent                        # project root
NB = HERE / "birdclef_2026_eda.ipynb"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# cell index -> output filename (cell indices confirmed from the notebook)
CELL_TO_NAME = {
    13: "eda_taxa.png",          # taxonomic composition bar chart
    17: "eda_rank.png",          # rank-frequency (log-y) + class-size histogram
    18: "eda_taxon_box.png",     # class-size boxplot by taxon
    20: "eda_rating.png",        # rating distribution / by collection (optional)
    23: "eda_geo.png",           # geographic scatter + Pantanal bbox
    28: "eda_duration.png",      # duration histograms (optional)
    33: "eda_spectrograms.png",  # 5 taxon spectrograms
    34: "eda_pam.png",           # PAM soundscape spectrogram
}

nb = json.loads(NB.read_text())
cells = nb["cells"]

written = []
for ci, name in CELL_TO_NAME.items():
    cell = cells[ci]
    png_b64 = None
    for out in cell.get("outputs", []):
        data = out.get("data", {})
        if "image/png" in data:
            png_b64 = data["image/png"]  # may be a str or list of str lines
    if png_b64 is None:
        print(f"  WARN cell {ci}: no image/png output found")
        continue
    if isinstance(png_b64, list):
        png_b64 = "".join(png_b64)
    raw = base64.b64decode(png_b64)
    (OUT / name).write_bytes(raw)
    written.append((name, len(raw)))
    print(f"  wrote {name:24s} {len(raw):>9,} bytes  (cell {ci})")

print(f"\n{len(written)} figures written to {OUT}")
