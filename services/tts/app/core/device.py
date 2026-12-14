import torch


def resolve_device(configured_device: str) -> str:
    if configured_device == "cpu":
        return "cpu"

    if configured_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if configured_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )

        return "cuda"

    raise ValueError(
        f"Unsupported device: {configured_device}"
    )
