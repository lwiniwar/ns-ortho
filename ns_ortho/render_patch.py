"""Runtime patch that adds the `ortho` subcommand to nerfstudio's render CLI.

nerfstudio's `ns-render` command is a static tyro CLI: the set of subcommands is
fixed in the `Commands` union inside ``nerfstudio.scripts.render``. This module
rebuilds that union with the :class:`ns_ortho.render_ortho.RenderOrtho`
subcommand appended, so that ``ns-render ortho ...`` works on a stock
nerfstudio installation without modifying any nerfstudio files.

The patch is idempotent and a no-op if an ``ortho`` subcommand already exists
(e.g. when running against a nerfstudio installation that was patched by hand).
"""

from __future__ import annotations

import typing
from typing import Any, List, Optional

from typing_extensions import Annotated

import tyro


def _iter_members(node: Any) -> List[Any]:
    """Collect the leaf members of a nested ``Union``/``Annotated`` structure.

    ``Annotated[X, meta...]`` wrappers are preserved as leaves when ``X`` is a
    plain type; containers (``Union[...]``) are recursed into. This works for
    the ``tyro.conf.FlagConversionOff[Union[...]]`` shape used by nerfstudio
    across tyro versions.
    """
    if getattr(node, "__metadata__", None):
        # Annotated[X, meta...]: recurse into X if it is a container, else keep
        # the whole annotated node (which carries the metadata).
        base = typing.get_args(node)[0]
        if typing.get_args(base):
            return _iter_members(base)
        return [node]
    args = typing.get_args(node)
    if not args:
        return [node]
    out: List[Any] = []
    for arg in args:
        out.extend(_iter_members(arg))
    return out


def _subcommand_names(members: List[Any]) -> set:
    """Names of all ``tyro.conf.subcommand(name=...)`` markers on the members."""
    names = set()
    for member in members:
        for meta in getattr(member, "__metadata__", ()):
            name = getattr(meta, "name", None)
            if isinstance(name, str):
                names.add(name)
    return names


def patch_render_cli(render_module: Any = None, ortho_cls: Any = None) -> bool:
    """Add the ``ortho`` subcommand to a nerfstudio render module's CLI union.

    Args:
        render_module: module exposing a ``Commands`` union; defaults to
            ``nerfstudio.scripts.render``.
        ortho_cls: dataclass to register as the ``ortho`` subcommand; defaults
            to :class:`ns_ortho.render_ortho.RenderOrtho`.

    Returns:
        ``True`` if the subcommand was added, ``False`` if it was already
        present (patch not needed).
    """
    if render_module is None:
        from nerfstudio.scripts import render as render_module
    if ortho_cls is None:
        from ns_ortho.render_ortho import RenderOrtho as ortho_cls

    commands = getattr(render_module, "Commands", None)
    if commands is None:
        raise RuntimeError("Render module has no `Commands` union to patch.")

    members = _iter_members(commands)
    if "ortho" in _subcommand_names(members):
        return False

    members = list(members) + [Annotated[ortho_cls, tyro.conf.subcommand(name="ortho")]]
    render_module.Commands = tyro.conf.FlagConversionOff[typing.Union[tuple(members)]]
    return True