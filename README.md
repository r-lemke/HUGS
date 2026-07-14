# HUGS

[▶ Demo video](HUGS-showcase.mp4)

**Hyperspectral Visualisation Using Gaussian Splatting in Lichtfeld Studio**

HUGS is a plugin for [Lichtfeld Studio](https://github.com/MrNeRF/LichtFeld-Studio) (LFS) that brings hyperspectral imagery into 3D Gaussian Splatting scenes. It takes hyperspectral captures, reconstructs an RGB point cloud from them, computes vegetation indices, and projects the resulting masks directly onto a pre-trained Gaussian Splat inside LFS.

---

## What it does

- **Reconstruction** — builds an RGB `.ply` from a set of hyperspectral `.tiff` captures, ready to be used as input for Gaussian Splatting.
- **Vegetation indices** — computes **NDVI** and **RVI** from the spectral bands.
- **Projection onto a trained splat** — lifts the 2D index maps into 3D and assigns them to the Gaussians of an already-trained scene.
- **Two masking modes:**
  - **Direct projection** — the NDVI/RVI maps are projected onto the Gaussians as-is.
  - **SAM-guided** — the index maps are instead used as prompt masks for [Segment Anything](https://github.com/facebookresearch/segment-anything), and the refined segmentation is projected. This tends to produce cleaner object boundaries on sparse or noisy inputs.

---

## Requirements

| Component | Version / Note |
|---|---|
| Lichtfeld Studio | Recent build with plugin support |
| Python | As bundled with the LFS plugin environment |
| PyTorch | **2.11.0** with **CUDA 12.8** support |
| GPU | NVIDIA GPU with CUDA 12.8-compatible driver |
| SAM checkpoint | Required only for the SAM-guided mode |

> The CUDA 12.8 requirement is strict — HUGS will not run on a CPU-only or mismatched Torch build.

---

## Installation

HUGS installs straight from GitHub using the Lichtfeld Studio plugin API. See the [plugin installation docs](https://lichtfeld.io/docs/guide/#install-from-github) for the general procedure.

From a Python console inside Lichtfeld Studio:

```python
import lichtfeld as lf

lf.plugins.install("r-lemke/HUGS")
# or, equivalently:
lf.plugins.install("https://github.com/r-lemke/HUGS")
```

The plugin is installed into `~/.lichtfeld/plugins/HUGS/`. Load it with:

```python
lf.plugins.load("HUGS")
```

**HUGS** then appears in the plugin panel.

### CUDA-enabled PyTorch

HUGS requires PyTorch **2.11.0 built against CUDA 12.8**, which is not available from the default PyPI index. Install it explicitly into the plugin's virtual environment:

```bash
~/.lichtfeld/plugins/hugs/.venv/bin/pip install torch==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu128
```

A CPU-only or mismatched Torch build will not work.

### SAM checkpoint

> The SAM-guided mode needs a Segment Anything checkpoint. Download one and place it in `~/.lichtfeld/plugins/hugs/checkpoints/`.
> You need to then change the checkpoint path in compareImages.compareSB line 17 to the specified path.
---

## Input data

HUGS currently expects **`.tiff` files exported from CuvisExport**, captured with a **Cubert** camera, and following the **Cuvis file-naming conventions**. Band ordering, file names and directory layout are all parsed according to those conventions.

Feeding the plugin data from another source — or renamed Cuvis data — will not work without modifying the loader.

---

## Usage

1. Load or train a Gaussian Splatting scene in Lichtfeld Studio.
2. Open the **HUGS** panel.
3. Point it at your directory of Cuvis `.tiff` captures.
4. Run the reconstruction to generate the RGB `.ply`.
5. Choose a mode:
   - **NDVI / RVI direct** — project the index maps straight onto the splat.
   - **SAM** — use the index maps as prompt masks and project the refined segmentation.
6. The resulting mask is applied to the Gaussians and can be inspected in the LFS viewport.

---

## Known limitations

- **Cuvis-only input.** File loading and naming are hardcoded to the CuvisExport / Cubert output format.
- **NIR false positives.** Materials with high NIR reflectance that aren't vegetation — dyed polyester, for example — can be picked up by NDVI/RVI thresholds. Interpret masks with that in mind.
- **SAM refinement is not always a win.** It helps recover coverage on sparse projections, but can erode already-accurate masks.

---

## Acknowledgements

Developed as part of a bachelor's thesis at Hochschule der Medien Stuttgart.

Built on top of Lichtfeld Studio, 3D Gaussian Splatting, and Segment Anything.

Parts of the code in this repository were generated or optimised with the assistance of Anthropic's Claude Opus 4.8.

---

## License

HUGS is released under the [MIT License](LICENSE) — free to use, modify and redistribute, including commercially.

Note that Lichtfeld Studio itself is GPLv3. MIT is GPLv3-compatible, so there is no conflict, but anyone distributing HUGS **combined** with LFS must comply with the GPLv3 terms of the combined work.

Dependencies are licensed separately and are not covered by this license:

| Dependency | License |
|---|---|
| Lichtfeld Studio | GPLv3 |
| PyTorch | BSD-3-Clause |
| Segment Anything | Apache-2.0 |
