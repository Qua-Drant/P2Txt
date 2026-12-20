# P2Txt — 3D Point Cloud Visualization & Multimodal VLM Scene Analyzer

[![CI](https://github.com/Qua-Drant/P2Txt/actions/workflows/ci.yml/badge.svg)](https://github.com/Qua-Drant/P2Txt/actions/workflows/ci.yml)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-5E6AD2.svg)](LICENSE)
![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB.svg)

[简体中文](README.md) | English

**P2Txt** is a desktop tool built with **PyQt6**, **Open3D**, and **Alibaba Cloud DashScope (`qwen-vl-max`)** for 3D point cloud visualization and multimodal scene understanding. It loads 5-column `.txt` point clouds in a background worker, renders three orthogonal 2D projections (Top / Front / Side), launches an interactive Open3D 3D viewer, and streams structured Markdown scene descriptions from Qwen-VL-Max.

![P2Txt English Light Mode](docs/images/ui_en_light.png)

<details>
<summary>View Chinese Dark Mode & Orthogonal Projection Triptych</summary>

![P2Txt Chinese Dark Mode](docs/images/ui_zh_dark.png)

![Synthetic Scene Orthogonal Projections](docs/images/views_triptych.png)

</details>

---

## Key Features

- **Modern Linear-Style Light & Dark UI**: Clean obsidian slate dark theme (`#0F1115`) and cool slate-white light theme (`#F7F8FA`), instant English / Chinese switching, and clear primary (`#5E6AD2`) vs. secondary action hierarchy.
- **Thread-Safe Headless Rendering Core**: `p2txt_core.py` uses object-oriented `Figure + FigureCanvasAgg` (zero `pyplot` global state) and automatically applies deterministic fixed-seed downsampling above 500,000 points.
- **Interactive Open3D 3D Viewer**: Pure NumPy vectorized semantic label-to-RGB mapping with consistent fallback to `Other` (`0`) across both 2D projections and 3D point clouds.
- **Streaming Multimodal VLM Analysis**: Automatically exports pure-ASCII `<=1280px` `*_vlm.png` thumbnails for `qwen-vl-max` to reduce token overhead while streaming Markdown scene summaries in real time.
- **Dual Background Workers & Safe API Key Governance**: Asynchronous `LoadRenderWorker` (single-pass file read, generation token anti-crosstalk, cancellable progress dialog) and `ApiWorker` (`QThread`); supports `DASHSCOPE_API_KEY` environment variable and never persists plaintext keys unless explicitly opted in.
- **Point Cloud Preprocessing CLI Scripts**: Includes `orgtxt2txt.py` (batch raw point cloud extraction) and `label_process.py` (multi-round annotation column merging).

---

## Quick Start

### 1. Requirements

- **Full Desktop GUI & Open3D Viewer**: Python `3.10` – `3.12` (matching `Open3D` prebuilt wheel availability; a dedicated Conda environment on Python `3.12` is recommended)
- **Headless Core, Preprocessing Scripts & Unit Tests**: Python `3.11` – `3.12`

### 2. Clone & Install Dependencies

```bash
git clone https://github.com/Qua-Drant/P2Txt.git
cd P2Txt

# Recommended: create an isolated Conda environment and install full runtime dependencies
conda create -n P2Txt python=3.12 -y
conda activate P2Txt
pip install -r requirements.txt
```

For headless servers or CI environments running only preprocessing scripts and core unit tests:

```bash
pip install -r requirements-dev.txt
```

### 3. Launch the App & Try the Bundled Sample Scene

An out-of-the-box synthetic urban street point cloud is bundled at `examples/scene_1.txt` (520 points spanning all `0–5` semantic classes, including negative coordinates):

```bash
python P2Txt_new.py
```

1. Click **"Load Point Cloud (.txt)"** and select `examples/scene_1.txt`;
2. Inspect the generated **Top / Front / Side** projections in the left tabs, or switch to **"3D View"** to open the interactive Open3D window;
3. Provide your DashScope API Key and click **"Analyze Scene with VLM"** to stream the scene analysis.

To deterministically regenerate or customize the synthetic sample:

```bash
python examples/make_sample.py -o examples/scene_1.txt --seed 2026
```

---

## Data Pipeline & Format Specification

### Standard 5-Column Point Cloud Format (GUI Input)

`P2Txt_new.py` reads whitespace-delimited 5-column `UTF-8` text files (`UTF-8 BOM` and `#` comments supported). The label column accepts both integers (`4`) and integer-valued floats produced by `label_process.py` (`4.00000000`):

```text
x y z intensity label
```

| Label ID | Class Name | Hex Color | Description |
| :---: | :--- | :---: | :--- |
| `0` | `Other` | `#A9A9A9` | Other objects / fallback color for unknown labels |
| `1` | `Buildings` | `#FF0000` | Building facades and roofs |
| `2` | `Trees` | `#228B22` | Trees and vegetation canopies |
| `3` | `Cars` | `#0000FF` | Vehicles |
| `4` | `Roads` | `#FFFF00` | Road surfaces |
| `5` | `Poles` | `#FFA500` | Streetlamps and utility poles |

### End-to-End Point Cloud Workflow

```text
Raw Point Cloud (.txt, >=7 columns)
   │
   ▼  python orgtxt2txt.py <raw_dir> [-o <out_dir>]
5-Column Scene File (scene_<id>.txt: cols 1, 2, 3, 7 + initial label 0)
   │
   ▼  Manual multi-pass labeling in external tools (e.g., CloudCompare; new columns with NaN on untouched points)
Multi-Column Annotated File (.txt, >=6 columns)
   │
   ▼  python label_process.py <annotated_multi_col.txt> <merged_5col.txt>
Standard 5-Column Labeled Point Cloud (.txt, rightmost non-NaN label shifted into column 5)
   │
   ▼  python P2Txt_new.py
Orthogonal 2D Projections + Open3D 3D Viewer + Qwen-VL-Max Multimodal Scene Analysis
```

### Preprocessing CLI Tools

1. **Raw Point Cloud Extraction (`orgtxt2txt.py`)**
   Scans regular `<prefix>_<id>.txt` files in sorted order, automatically skips existing `scene_<id>.txt` outputs and standalone `out` segment files, and pre-checks the entire batch for ID collisions before writing any file:
   ```bash
   # Write converted scenes to a separate output directory (recommended)
   python orgtxt2txt.py path/to/raw_clouds -o path/to/converted_scenes

   # Or write back into the input directory
   python orgtxt2txt.py path/to/raw_clouds
   ```

2. **Multi-Column Label Merging (`label_process.py`)**
   Iteratively shifts non-`NaN` labels from trailing columns (`>=6` columns) into the 5th column and writes a 5-column `.txt`:
   ```bash
   python label_process.py path/to/annotated_6col.txt path/to/final_5col.txt
   ```

---

## DashScope API Key Configuration & Security

To run VLM scene analysis, obtain an API Key from the [Alibaba Cloud DashScope Console](https://dashscope.console.aliyun.com/):

1. **Resolution Priority**: `Non-empty UI input box` → `DASHSCOPE_API_KEY environment variable` → `Saved configuration (when opted in)`.
2. **Recommended Environment Variable Setup (Zero Disk Persistence)**:
   ```powershell
   # PowerShell
   $env:DASHSCOPE_API_KEY = "sk-your-dashscope-key"
   python P2Txt_new.py
   ```
   ```bash
   # Bash / macOS / Linux
   export DASHSCOPE_API_KEY="sk-your-dashscope-key"
   python P2Txt_new.py
   ```
   When `DASHSCOPE_API_KEY` is detected and the input field is empty, the UI only displays a placeholder hint and **never copies the environment key into the input field**, preventing accidental persistence.
3. **Opt-In Persistence Only**: The **"Remember Key"** checkbox is unchecked by default; whenever unchecked, both startup and `save_settings()` actively purge any legacy `api_key` entry from `QSettings`.

---

## Repository Structure

```text
P2Txt/
├── P2Txt_new.py                 # PyQt6 desktop application (Linear light/dark UI + dual worker threads)
├── p2txt_core.py                # Headless core (point cloud validation, vectorized RGB, Agg 2D rendering, VLM thumbnails)
├── orgtxt2txt.py                # Batch raw multi-column point cloud converter CLI
├── label_process.py             # Multi-column label merge CLI
├── examples/
│   ├── make_sample.py           # Deterministic synthetic street-scene generator
│   └── scene_1.txt              # Ready-to-load synthetic sample (520 points, classes 0–5, negative coords)
├── docs/
│   └── images/                  # Showcase UI screenshots and projection triptych
├── tests/                       # Automated unit test suite (headless core + PyQt6 offscreen tests)
├── .github/workflows/ci.yml     # GitHub Actions CI workflow
├── requirements.txt             # Full desktop runtime dependencies
├── requirements-dev.txt         # Lightweight headless test & CLI dependencies
├── ico.png                      # Application window icon
├── LICENSE                      # MITNC-1.0 License (source-available)
├── README.md                    # Chinese documentation
└── README.en.md                 # English documentation
```

---

## Running Tests

```bash
# Syntax check
python -m py_compile P2Txt_new.py p2txt_core.py label_process.py orgtxt2txt.py examples/make_sample.py

# Full unit test suite (runs offscreen GUI tests when PyQt6 is installed; cleanly skips GUI tests in headless environments)
QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -v
```

---

## License

Released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`), a source-available license (not an OSI-approved open-source license). Copyright (c) 2025-2026 Qua-Drant.
