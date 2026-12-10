"""Orthophoto rendering from a trained nerfstudio model.

Renders a nadir-view (top-down) orthophoto over the footprint of the training
cameras and writes two georeferenced GeoTIFFs:

- an RGB orthophoto (`--output_path`, default `renders/orthophoto.tif`)
- a derived elevation / DSM raster (`<stem>_elevation.tif`)

The output raster is georeferenced with the CRS given by `--crs` (default
`EPSG:25832`), so the result can be opened directly in GIS software.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin
from rich import box, style
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from nerfstudio.cameras.cameras import RayBundle
from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManagerConfig
from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanagerConfig
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.scripts.render import BaseRender
from nerfstudio.utils.eval_utils import eval_setup
from nerfstudio.utils.rich_utils import CONSOLE, ItersPerSecColumn


@dataclass
class RenderOrtho(BaseRender):
    """Render an orthophoto view."""

    load_config: Path
    """Path to config YAML file."""
    data: Optional[Path] = None
    """Override path to the dataset."""
    output_path: Path = Path("renders/orthophoto.tif")
    """Path to output file."""
    resolution: float = 0.1
    """Resolution of the output file (in CRS units)"""
    crs: str = "EPSG:25832"
    """CRS of the source dataset coordinates (e.g. 'EPSG:25832', 'EPSG:4326')."""
    eval_num_rays_per_chunk: Optional[int] = None
    """Specifies number of rays per chunk during eval. If None, use the value in the config file."""

    def main(self) -> None:
        """Main function."""

        def update_config(config: TrainerConfig) -> TrainerConfig:
            data_manager_config = config.pipeline.datamanager
            assert isinstance(data_manager_config, (VanillaDataManagerConfig, FullImageDatamanagerConfig))
            data_manager_config.eval_num_images_to_sample_from = 1
            data_manager_config.eval_num_times_to_repeat_images = -1
            if isinstance(data_manager_config, VanillaDataManagerConfig):
                data_manager_config.train_num_images_to_sample_from = 1
                data_manager_config.train_num_times_to_repeat_images = -1
            if self.data is not None:
                data_manager_config.data = self.data
            if self.downscale_factor is not None:
                assert hasattr(data_manager_config.dataparser, "downscale_factor")
                setattr(data_manager_config.dataparser, "downscale_factor", self.downscale_factor)
            return config

        config, pipeline, _, _ = eval_setup(
            self.load_config,
            eval_num_rays_per_chunk=self.eval_num_rays_per_chunk,
            test_mode="inference",
            update_config_callback=update_config,
        )

        data_manager_config = config.pipeline.datamanager
        datamanager = data_manager_config.setup(test_mode="train", device=pipeline.device)
        dataset = datamanager.train_dataset
        transforms_file = config.load_dir.parent / "dataparser_transforms.json"

        with open(transforms_file, "r", encoding="utf-8") as file:
            dataparser_transforms = json.load(file)

        # Nerfstudio's forward mapping is:
        #
        #   p_internal = scale * (R @ p_world + t)
        #
        # where p_world is the coordinate system stored in transforms.json.
        transform = np.asarray(
            dataparser_transforms["transform"],
            dtype=np.float64,
        )

        scale = float(dataparser_transforms["scale"])

        if transform.shape != (3, 4):
            raise RuntimeError(
                "Expected dataparser transform shape (3, 4), "
                f"but got {transform.shape}."
            )

        R_world_to_internal = transform[:, :3]
        t_world_to_internal = transform[:, 3]
        # dataset.cameras.camera_to_worlds are in Nerfstudio internal space.
        c2ws_internal = (
            dataset.cameras.camera_to_worlds.detach().cpu().numpy()
        )

        camera_positions_internal = c2ws_internal[:, :3, 3]

        # Invert:
        #
        # p_internal = scale * (R @ p_world + t)
        #
        # p_world = R.T @ (p_internal / scale - t)
        #
        # For row-vector NumPy arrays:
        #
        # world = (internal / scale - t) @ R
        camera_positions_world = (
                                         camera_positions_internal / scale - t_world_to_internal
                                 ) @ R_world_to_internal

        min_x = float(camera_positions_world[:, 0].min())
        max_x = float(camera_positions_world[:, 0].max())

        min_y = float(camera_positions_world[:, 1].min())
        max_y = float(camera_positions_world[:, 1].max())

        min_z = float(camera_positions_world[:, 2].min())
        max_z = float(camera_positions_world[:, 2].max())

        # Start the rays above all cameras.
        # Increase this if vegetation/buildings appear clipped.
        z_margin = max(self.resolution * 10.0, 5.0)
        ray_start_z_world = max_z + z_margin

        CONSOLE.print(
            "World camera bounding box:\n"
            f"  X: {min_x} .. {max_x}\n"
            f"  Y: {min_y} .. {max_y}\n"
            f"  Z: {min_z} .. {max_z}\n"
            f"  ray start Z: {ray_start_z_world}"
        )

        # Rays are sampled at pixel centers.
        xs = np.arange(
            min_x + self.resolution / 2.0,
            max_x,
            self.resolution,
            dtype=np.float64,
            )

        ys = np.arange(
            min_y + self.resolution / 2.0,
            max_y,
            self.resolution,
            dtype=np.float64,
            )

        if len(xs) == 0 or len(ys) == 0:
            raise RuntimeError(
                "The orthophoto grid is empty. "
                "Check the camera bounds and requested resolution."
            )

        # Array dimensions:
        #
        # xx.shape == yy.shape == (height, width)
        #
        # width  = number of world-X samples
        # height = number of world-Y samples
        xx, yy = np.meshgrid(xs, ys, indexing="xy")

        height, width = xx.shape

        CONSOLE.print(
            f"Orthophoto dimensions: {width} x {height} pixels"
        )

        # World/project coordinates:
        # X/Y = ground plane
        # Z   = elevation
        origins_world = np.stack(
            [
                xx.ravel(),
                yy.ravel(),
                np.full(xx.size, ray_start_z_world),
            ],
            axis=-1,
        )

        direction_world = np.array(
            [0.0, 0.0, -1.0],
            dtype=np.float64,
        )

        # Convert origins from world coordinates to internal Nerfstudio space.
        #
        # Row-vector form of:
        #
        # p_internal = scale * (R @ p_world + t)

        origins_internal = (
                                   origins_world @ R_world_to_internal.T
                                   + t_world_to_internal
                           ) * scale

        direction_internal = R_world_to_internal @ direction_world
        direction_internal /= np.linalg.norm(direction_internal)

        # The Nerfstudio model expects pixel-area-like values in internal units.
        pixel_area_internal = (self.resolution * scale) ** 2

        pipeline.model.eval()
        chunk_size = (
            self.eval_num_rays_per_chunk
            if self.eval_num_rays_per_chunk is not None
            else config.pipeline.model.eval_num_rays_per_chunk
        )

        if chunk_size is None or chunk_size <= 0:
            raise RuntimeError(f"Invalid eval ray chunk size: {chunk_size}")

        rendered_rgb: list[np.ndarray] = []
        rendered_depth: list[np.ndarray] = []

        direction_tensor = torch.tensor(
            direction_internal,
            dtype=torch.float32,
            device=pipeline.device,
        )

        progress = Progress(
            TextColumn(":movie_camera: Rendering :movie_camera:"),
            BarColumn(),
            TaskProgressColumn(
                text_format="[progress.percentage]{task.completed}/{task.total:>.0f}({task.percentage:>3.1f}%)",
                show_speed=True,
            ),
            ItersPerSecColumn(suffix="fps"),
            TimeRemainingColumn(elapsed_when_finished=False, compact=False),
            TimeElapsedColumn(),
        )

        with progress:
            with torch.no_grad():
                for start in progress.track(
                        range(0, len(origins_internal), chunk_size),
                        description="",
                ):
                    block = origins_internal[start : start + chunk_size]

                    origins = torch.as_tensor(
                        block,
                        dtype=torch.float32,
                        device=pipeline.device,
                    )

                    directions = direction_tensor.expand(
                        origins.shape[0],
                        -1,
                    ).contiguous()

                    raybundle = RayBundle(
                        origins=origins,
                        directions=directions,
                        pixel_area=torch.full(
                            (origins.shape[0], 1),
                            pixel_area_internal,
                            dtype=torch.float32,
                            device=pipeline.device,
                        ),
                        camera_indices=torch.zeros(
                            (origins.shape[0], 1),
                            dtype=torch.long,
                            device=pipeline.device,
                        ),
                        times=None,
                        metadata={},
                    )

                    outputs = pipeline.model(ray_bundle=raybundle)

                    if "rgb" in outputs:
                        rgb = outputs["rgb"][..., :3]
                    elif "rgba" in outputs:
                        rgb = outputs["rgba"][..., :3]
                    else:
                        raise RuntimeError(
                            "No rgb or rgba output was returned by the model."
                        )

                    if "depth" not in outputs:
                        raise RuntimeError(
                            "No depth output was returned by the model."
                        )

                    rendered_rgb.append(rgb.detach().cpu().numpy())
                    rendered_depth.append(
                        outputs["depth"].detach().cpu().numpy()
                    )

        render_rgb = np.concatenate(rendered_rgb, axis=0).reshape(
            height,
            width,
            3,
        )

        depth_internal = np.concatenate(rendered_depth, axis=0)[..., 0].reshape(
            height,
            width,
        )
        # Internal model depth is in Nerfstudio internal distance units.
        # Undo only the global Nerfstudio scale.
        depth_world = depth_internal / scale

        # Surface elevation in original Pix4D/project coordinates:
        #
        # z_surface = z_ray_start - ray_depth
        elevation_world = (
                ray_start_z_world - depth_world
        ).astype(np.float32)
        # Raster rows currently go from low Y to high Y because ys is ascending.
        #
        # GeoTIFF rows conventionally begin at the top/north side, i.e. max Y.
        render_rgb = render_rgb[::-1, :, :]
        elevation_world = elevation_world[::-1, :]

        rgb_uint8 = (
                np.clip(render_rgb, 0.0, 1.0) * 255.0
        ).round().astype(np.uint8)

        # xs/ys are pixel centers.
        #
        # rasterio.from_origin() expects the OUTER top-left pixel corner.
        world_transform = from_origin(
            west=float(xs[0] - self.resolution / 2.0),
            north=float(ys[-1] + self.resolution / 2.0),
            xsize=float(self.resolution),
            ysize=float(self.resolution),
        )

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # RGB orthophoto GeoTIFF.
        with rasterio.open(
                self.output_path,
                "w",
                driver="GTiff",
                width=width,
                height=height,
                count=3,
                dtype=rasterio.uint8,
                crs=self.crs,
                transform=world_transform,
                compress="lzw",
                photometric="RGB",
        ) as dst:
            # Rasterio uses [band, row, column].
            dst.write(np.moveaxis(rgb_uint8, -1, 0))

        # Elevation / DSM GeoTIFF.
        depth_path = self.output_path.with_name(
            f"{self.output_path.stem}_elevation.tif"
        )

        with rasterio.open(
                depth_path,
                "w",
                driver="GTiff",
                width=width,
                height=height,
                count=1,
                dtype=rasterio.float32,
                crs=self.crs,
                transform=world_transform,
                compress="lzw",
                nodata=-9999.0,
        ) as dst:
            dst.write(elevation_world, 1)

        table = Table(
            title=None,
            show_header=False,
            box=box.MINIMAL,
            title_style=style.Style(bold=True),
        )

        table.add_row("Orthophoto projection", str(self.output_path))
        table.add_row("Depth map (height map)", str(depth_path))
        CONSOLE.print(Panel(table, title="[bold][green]:tada: Render Complete :tada:[/bold]", expand=False))