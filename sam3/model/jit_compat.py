"""TorchScript compatibility helpers for PyTorch versions that removed torch.jit.script."""

import torch


def jit_script(obj):
    """Script a function or module when TorchScript is available, otherwise return it unchanged."""
    script = getattr(getattr(torch, "jit", None), "script", None)
    if script is None:
        return obj
    return script(obj)
