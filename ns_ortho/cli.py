"""Console-script entrypoints for ns-ortho."""

from __future__ import annotations

import sys


def ortho_entrypoint() -> None:
    """Entrypoint for the standalone ``ns-render-ortho`` command.

    Exposes the same options as ``ns-render ortho`` without requiring the
    ns-render CLI wrapper.
    """
    import tyro

    tyro.extras.set_accent_color("bright_yellow")
    from ns_ortho.render_ortho import RenderOrtho

    tyro.cli(RenderOrtho).main()


def render_entrypoint() -> None:
    """Entrypoint for the ``ns-render`` command (shadow of nerfstudio's).

    Patches nerfstudio's render CLI to include the ``ortho`` subcommand and
    then delegates to the stock ``ns-render`` entrypoint, so all built-in
    subcommands keep working. If the patch cannot be applied (e.g. ns-ortho is
    no longer installed but its wrapper script remains), plain nerfstudio
    behaviour is preserved.
    """
    try:
        from ns_ortho.render_patch import patch_render_cli

        patch_render_cli()
    except Exception as exc:  # pragma: no cover - defensive
        print(
            f"ns-ortho: could not add the 'ortho' subcommand ({exc}); "
            "continuing with plain ns-render.",
            file=sys.stderr,
        )
    from nerfstudio.scripts.render import entrypoint

    entrypoint()