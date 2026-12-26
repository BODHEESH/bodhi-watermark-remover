"""BODHI Unwatermark: free and open-source video watermark removal."""

from .config import Config, load_config
from .pipeline import BatchResult, process_batch, process_video
from .utils import BodhiError
from .version import __version__

__all__ = [
    "BatchResult",
    "BodhiError",
    "Config",
    "__version__",
    "load_config",
    "process_batch",
    "process_video",
]
