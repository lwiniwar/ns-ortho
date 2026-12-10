# ns-ortho: orthophoto rendering for nerfstudio

ns-ortho is a [nerfstudio](https://docs.nerf.studio) plugin that adds an
**orthophoto rendering** command. From a trained nerfstudio model it renders a
nadir (top-down) view over the footprint of the training cameras and writes
**georeferenced GeoTIFFs** that open directly in QGIS/ArcGIS/etc.:

| Output | Contents |
|---|---|
| `orthophoto.tif` (default) | RGB orthophoto, 3-band uint8 GeoTIFF |
| `<stem>_elevation.tif` | derived elevation / DSM raster, float32 GeoTIFF (nodata `-9999`) |

Both rasters are tagged with the CRS you pass via `--crs` (default
`EPSG:25832`) and a pixel grid of `--resolution` (default `0.1` in CRS units),
so they are immediately georeferenced.

It installs as a normal Python package **on top of** nerfstudio and adds:

| Command | What it does |
|---|---|
| `ns-render ortho` | Orthophoto render as a subcommand of the stock `ns-render` CLI |
| `ns-render-ortho` | The same command as a standalone CLI (identical options) |

Nerfstudio itself is not modified: the `ortho` subcommand is injected at
runtime into nerfstudio's render CLI, and all stock `ns-*` commands behave as
before.

---

## 1. Requirements

- A nerfstudio environment with **nerfstudio 1.1.5 or newer**, a CUDA GPU, and
  the usual nerfstudio dependencies (torch, tyro, rich, ...).
- `rasterio` (the only extra dependency; pulled in automatically).

Check from inside your nerfstudio container/environment:

```bash
python -c "import nerfstudio, importlib.metadata as m; print(m.version('nerfstudio'))"
```

## 2. Installation

### From PyPI

```bash
pip install ns-ortho
```

### From source

```bash
pip install .            # or: pip install -e .
```

If you want to keep pip from touching anything else in a working container
(nerfstudio/torch are already satisfied anyway):

```bash
pip install . --no-deps && pip install rasterio
```

### Note on the `ns-render` wrapper

ns-ortho ships its own `ns-render` script that patches nerfstudio's render CLI
to include `ortho` and then delegates to the stock entrypoint. Because it
overwrites the `ns-render` script installed by nerfstudio:

- Install ns-ortho **after** nerfstudio (the normal order).
- If you later upgrade or reinstall nerfstudio, **reinstall ns-ortho
  afterwards** (`pip install --force-reinstall --no-deps ns-ortho`), otherwise
  `ns-render` reverts to the stock CLI and the `ortho` subcommand disappears.
  Everything else keeps working either way.
- If you prefer not to shadow anything, use the standalone `ns-render-ortho`
  command instead; it works regardless of installation order.

## 3. Usage

Render an orthophoto from a trained model config (the same config you would
pass to `ns-render`):

```bash
ns-render ortho --load-config outputs/<run>/<timestamp>/config.yml
```

Example with explicit options:

```bash
ns-render ortho \
    --load-config outputs/myrun/2026-12-01_120000/config.yml \
    --output-path renders/site_ortho.tif \
    --resolution 0.05 \
    --crs EPSG:25832
```

Standalone equivalent (same options):

```bash
ns-render-ortho --load-config outputs/myrun/2026-12-01_120000/config.yml --resolution 0.05
```

### Options

| Option | Default | Description |
|---|---|---|
| `--load-config` | (required) | Path to the training config YAML of a trained model. |
| `--data` | `None` | Override path to the dataset. |
| `--output-path` | `renders/orthophoto.tif` | Output GeoTIFF path (elevation raster is written next to it as `<stem>_elevation.tif`). |
| `--resolution` | `0.1` | Pixel size of the output raster, in CRS units (e.g. meters for EPSG:25832). |
| `--crs` | `EPSG:25832` | CRS of the source dataset coordinates (e.g. `EPSG:25832`, `EPSG:4326`). |
| `--eval-num-rays-per-chunk` | config value | Rays per forward-pass chunk. |
| `--downscale-factor` | `1.0` | Scaling factor applied to the input image resolution. |

### How it works

1. The trained pipeline is loaded via nerfstudio's `eval_setup` and the
   training datamanager is set up to read camera poses.
2. Camera positions are transformed from nerfstudio's internal scene space
   back to the world/project coordinates stored in `transforms.json`
   (`dataparser_transforms.json` next to the config).
3. A grid of nadir ray origins covering the camera footprint (in world
   coordinates) is cast downward through the model in chunks.
4. RGB and depth are reassembled into a raster; depth is converted to surface
   elevation (`z_ray_start - depth`) and both rasters are written as
   LZW-compressed GeoTIFFs with the requested CRS and resolution.

Notes:

- The ray origin is placed `max(10 * resolution, 5)` units above the highest
  camera; if vegetation or buildings appear clipped, this margin can be
  increased by editing `RenderOrtho.main` (or re-rendering with a coarser
  `--resolution`).
- Very large training images are handled: the package disables PIL's
  decompression-bomb guard on import.
- Checkpoints are loaded with `weights_only` disabled (via the
  `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` environment variable, same mechanism as
  the CENS plugin), so torch >= 2.6 works out of the box.

## 4. Releasing to PyPI

```bash
pip install build twine
python -m build          # produces dist/ns_ortho-<version>-py3-none-any.whl and .tar.gz
python -m twine upload dist/*
```

Bump `version` in `pyproject.toml` for each release. The package is pure
Python (no compiled extensions), so a single `py3-none-any` wheel covers all
platforms.

## 5. AI assistance

This repository and parts of the code were created with the help of
generative AI (Qwen4, Qwen3-coder-next).