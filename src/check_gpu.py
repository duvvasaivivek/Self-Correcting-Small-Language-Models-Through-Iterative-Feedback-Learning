"""Verify that PyTorch can run BF16 training operations on the laptop GPU."""

import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch


def check_gpu():
    result = {
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "packages": {},
        "bf16_backward_pass": False,
    }
    for name in ("transformers", "datasets", "peft", "accelerate", "matplotlib", "pytest"):
        try:
            result["packages"][name] = version(name)
        except PackageNotFoundError:
            result["packages"][name] = None
    if not result["cuda_available"]:
        return result

    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    result["gpu"] = properties.name
    result["vram_mib"] = round(properties.total_memory / 2**20)
    with torch.cuda.device(device):
        result["bf16_supported"] = torch.cuda.is_bf16_supported()
    if result["bf16_supported"]:
        values = torch.ones((16, 16), device=device, dtype=torch.bfloat16, requires_grad=True)
        loss = (values @ values).float().mean()
        loss.backward()
        result["bf16_backward_pass"] = bool(
            torch.all(values.grad == 0.125).item() and loss.item() == 16
        )
    return result


if __name__ == "__main__":
    result = check_gpu()
    output = json.dumps(result, indent=2) + "\n"
    print(output, end="")
    if len(sys.argv) == 2:
        path = Path(sys.argv[1])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output, encoding="utf-8")
    raise SystemExit(0 if result["bf16_backward_pass"] else 1)
