from .crgnet import CRGNet
from .dm_obnet import DMOBNet, build_dm_obnet


def build_model(model_kwargs: dict):
    """Unified factory loading CRGNet or legacy/v9 DMOBNet checkpoints cleanly."""
    kw = dict(model_kwargs)
    arch = kw.get("arch")
    if arch == "crgnet":
        kw.pop("arch")
        return CRGNet(**kw)
    return DMOBNet(**kw)


__all__ = ["CRGNet", "DMOBNet", "build_dm_obnet", "build_model"]
