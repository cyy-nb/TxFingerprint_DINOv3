"""Print the runtime environment and whether experiment inputs are present."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import cv2
import lmdb
import numba
import numpy as np
import torch
import torchsig
import transformers

from txfpdinov3.config import load_config, project_path


def main() -> None:
    config = load_config()
    print(f"python       {sys.version.split()[0]}")
    print(f"torch        {torch.__version__}")
    print(f"torchvision   {__import__('torchvision').__version__}")
    print(f"transformers {transformers.__version__}")
    print(f"torchsig     {torchsig.__version__}")
    print(f"numpy        {np.__version__}")
    print(f"numba        {numba.__version__}")
    print(f"opencv       {cv2.__version__}")
    print(f"lmdb         {lmdb.__version__}")
    print(f"cuda         {torch.version.cuda} | available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        print(f"gpu          {properties.name} | {properties.total_memory / 2**30:.1f} GB")

    data_root = project_path(config, "data_root")
    print(f"data root    {data_root}")
    for name in (
        "source_qpsk_iq_len4096.h5",
        "formal_2048_600scene.h5",
        "formal_2048_600scene.json",
        "token_2048_3000scene.h5",
        "token_2048_3000scene.json",
    ):
        path = data_root / name
        print(f"  {name} | exists={path.is_file()}")
    cache_dir = project_path(config, "cache_dir")
    backbone_dir = project_path(config, "backbone_dir")
    print(f"feature cache {cache_dir} | exists={cache_dir.is_dir()}")
    print(
        f"backbone      {backbone_dir} | "
        f"weights={any(backbone_dir.glob('*.safetensors')) or any(backbone_dir.glob('*.bin'))}"
    )
    print(
        f"disk free    {shutil.disk_usage(PROJECT_ROOT).free / 2**30:.1f} GiB "
        f"on the project volume"
    )


if __name__ == "__main__":
    main()
