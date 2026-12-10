"""ns-ortho: orthophoto rendering for nerfstudio.

Adds a `ortho` subcommand to nerfstudio's render CLI (`ns-render ortho`), which
renders a georeferenced orthophoto (RGB GeoTIFF) plus a derived elevation/DSM
GeoTIFF from a trained nerfstudio model.
"""

import os
import warnings

# torch >= 2.6 defaults torch.load(weights_only=True), which cannot load
# nerfstudio checkpoints (ns-render / ns-eval / ns-export). Same workaround as
# the CENS plugin; only affects call sites that don't pass weights_only
# explicitly, and an existing env value wins.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

# Drone/aerial imagery often exceeds PIL's decompression-bomb limits. The stock
# nerfstudio dataset loader refuses such images; disable the guard so large
# training images can be processed.
try:  # pragma: no cover - trivial guard
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    warnings.simplefilter("ignore", Image.DecompressionBombWarning)
except ImportError:  # Pillow not installed (e.g. minimal test env)
    pass