import torch


def get_device(force_cpu: bool = False) -> torch.device:
    if force_cpu or not torch.backends.mps.is_available():
        return torch.device("cpu")
    try:
        torch.zeros(1).to("mps")
        return torch.device("mps")
    except Exception:
        print("WARNING: MPS unavailable → CPU fallback")
        return torch.device("cpu")


def make_contiguous(model: torch.nn.Module) -> None:
    """Prevent MPS non-contiguous tensor bugs."""
    for p in model.parameters():
        p.data = p.data.contiguous()
