"""Tests for the ns-render CLI patch.

These tests use a fake render module (no nerfstudio/torch required) that
mimics the ``tyro.conf.FlagConversionOff[Union[Annotated[..., subcommand]]]``
structure of ``nerfstudio.scripts.render``.
"""

import dataclasses
import typing
from typing_extensions import Annotated

import tyro

from ns_ortho.render_patch import _iter_members, _subcommand_names, patch_render_cli


@dataclasses.dataclass
class FakeRenderCameraPath:
    x: int = 1


@dataclasses.dataclass
class FakeRenderInterpolated:
    y: int = 2


@dataclasses.dataclass
class FakeOrtho:
    load_config: str = "config.yml"


def _make_module(with_ortho: bool = False):
    members = [
        Annotated[FakeRenderCameraPath, tyro.conf.subcommand(name="camera-path")],
        Annotated[FakeRenderInterpolated, tyro.conf.subcommand(name="interpolate")],
    ]
    if with_ortho:
        members.append(Annotated[FakeOrtho, tyro.conf.subcommand(name="ortho")])

    class FakeRenderModule:
        Commands = tyro.conf.FlagConversionOff[typing.Union[tuple(members)]]

    return FakeRenderModule


def test_iter_members_finds_all_subcommands():
    module = _make_module()
    members = _iter_members(module.Commands)
    assert _subcommand_names(members) == {"camera-path", "interpolate"}


def test_patch_adds_ortho_subcommand():
    module = _make_module()
    added = patch_render_cli(render_module=module, ortho_cls=FakeOrtho)
    assert added is True
    names = _subcommand_names(_iter_members(module.Commands))
    assert names == {"camera-path", "interpolate", "ortho"}


def test_patch_is_idempotent():
    module = _make_module()
    assert patch_render_cli(render_module=module, ortho_cls=FakeOrtho) is True
    # Second patch must not add a duplicate.
    assert patch_render_cli(render_module=module, ortho_cls=FakeOrtho) is False
    names = _subcommand_names(_iter_members(module.Commands))
    assert sorted(names) == ["camera-path", "interpolate", "ortho"]


def test_patch_skips_existing_ortho():
    module = _make_module(with_ortho=True)
    assert patch_render_cli(render_module=module, ortho_cls=FakeOrtho) is False
    names = _subcommand_names(_iter_members(module.Commands))
    assert sorted(names) == ["camera-path", "interpolate", "ortho"]


def test_patched_commands_parses_with_tyro():
    module = _make_module()
    patch_render_cli(render_module=module, ortho_cls=FakeOrtho)
    # The rebuilt union must still be a valid tyro CLI.
    result = tyro.cli(module.Commands, args=["ortho", "--load-config", "foo.yml"])
    assert isinstance(result, FakeOrtho)
    assert result.load_config == "foo.yml"
    # Existing subcommands are untouched.
    result = tyro.cli(module.Commands, args=["camera-path", "--x", "3"])
    assert isinstance(result, FakeRenderCameraPath)
    assert result.x == 3