"""Print the runtime environment and whether experiment inputs are present.

Dependencies are probed rather than imported at module scope so a partial install
still produces a readable report instead of an ImportError traceback.

Exit code 0 means every stage dependency is importable; 1 means something is
missing and the report names it.
"""

from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# import name -> (display name, which pipeline stage needs it)
STAGE_DEPS = {
    "numpy": ("numpy", "all"),
    "scipy": ("scipy", "synth"),
    "h5py": ("h5py", "synth"),
    "yaml": ("PyYAML", "all"),
    "torch": ("torch", "synth/imaging/detect"),
    "torchvision": ("torchvision", "detect"),
    "transformers": ("transformers", "detect"),
    "sklearn": ("scikit-learn", "detect"),
    "matplotlib": ("matplotlib", "report"),
    "cv2": ("opencv-python", "report/imaging"),
    "lmdb": ("lmdb", "legacy"),
    "numba": ("numba", "legacy"),
    "torchsig": ("torchsig", "synth"),
    "huggingface_hub": ("huggingface-hub", "detect"),
    "docx": ("python-docx", "report"),
    "fastapi": ("fastapi", "web-agent"),
    "uvicorn": ("uvicorn", "web-agent"),
    "httpx": ("httpx", "web-agent"),
}


def probe() -> tuple[dict[str, str], list[str]]:
    versions: dict[str, str] = {}
    missing: list[str] = []
    for module_name, (display, stage) in STAGE_DEPS.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # missing, broken, or failing on import
            missing.append(f"{display} ({stage}): {type(exc).__name__}: {exc}")
            continue
        versions[display] = getattr(module, "__version__", "unknown")
    return versions, missing


def main() -> int:
    print(f"python       {sys.version.split()[0]}")
    print(f"executable   {sys.executable}")
    print(f"project root {PROJECT_ROOT}")

    versions, missing = probe()
    for display in sorted(versions):
        print(f"{display:<12} {versions[display]}")

    torch = sys.modules.get("torch")
    if torch is not None:
        print(f"cuda         {torch.version.cuda} | available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            print(f"gpu          {properties.name} | {properties.total_memory / 2**30:.1f} GB")

    if missing:
        print()
        print("missing or broken packages:")
        for entry in missing:
            print(f"  - {entry}")

    try:
        from txfpdinov3.config import load_config, project_path

        config = load_config()
        data_root = project_path(config, "data_root")
        print(f"\ndata root    {data_root}")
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
        weights = any(backbone_dir.glob("*.safetensors")) or any(backbone_dir.glob("*.bin"))
        print(f"backbone      {backbone_dir} | weights={weights}")
    except Exception as exc:
        print(f"\ncannot read project config: {type(exc).__name__}: {exc}")

    print(
        f"disk free    {shutil.disk_usage(PROJECT_ROOT).free / 2**30:.1f} GiB "
        f"on the project volume"
    )
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
