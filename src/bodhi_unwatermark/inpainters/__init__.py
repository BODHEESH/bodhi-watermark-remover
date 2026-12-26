"""Inpainting engines and the registry that makes them pluggable.

Built-in engines are ``telea``, ``ns`` and ``lama``. Another package can add one
by calling :func:`register_inpainter`, or by declaring an entry point in the
``bodhi_unwatermark.inpainters`` group, which also makes it available to the
command line. Either way the value is a function that takes a ``Config`` and
returns an :class:`Inpainter`.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib.metadata import entry_points

from ..config import Config
from ..utils import BodhiError
from .base import Inpainter

InpainterFactory = Callable[[Config], Inpainter]

ENTRY_POINT_GROUP = "bodhi_unwatermark.inpainters"


def _opencv(config: Config) -> Inpainter:
    from .opencv_inpainter import OpenCVInpainter

    return OpenCVInpainter(config.method, config.radius)


def _lama(config: Config) -> Inpainter:
    from .lama_inpainter import LamaInpainter

    return LamaInpainter(config.device, config.model_path)


_REGISTRY: dict[str, InpainterFactory] = {"telea": _opencv, "ns": _opencv, "lama": _lama}


def register_inpainter(name: str, factory: InpainterFactory) -> None:
    """Make an engine available as ``method: <name>``."""
    _REGISTRY[name] = factory


def available_inpainters() -> list[str]:
    plugins = {entry.name for entry in entry_points(group=ENTRY_POINT_GROUP)}
    return sorted(plugins | set(_REGISTRY))


def create_inpainter(config: Config) -> Inpainter:
    """Build the engine that ``config.method`` names."""
    factory = _REGISTRY.get(config.method)
    if factory is None:
        for entry in entry_points(group=ENTRY_POINT_GROUP, name=config.method):
            factory = entry.load()
    if factory is None:
        raise BodhiError(
            f"Unknown method {config.method!r}. Available: {', '.join(available_inpainters())}"
        )
    return factory(config)


__all__ = [
    "ENTRY_POINT_GROUP",
    "Inpainter",
    "InpainterFactory",
    "available_inpainters",
    "create_inpainter",
    "register_inpainter",
]
