from .config import load_config
try:
    from .dataset import MultimodalPitchDataset
    from .model import MultimodalAVModel
    from .losses import compute_total_loss
except (ImportError, ModuleNotFoundError):
    MultimodalPitchDataset = None  # type: ignore
    MultimodalAVModel = None  # type: ignore
    compute_total_loss = None  # type: ignore
