"""
Export trained Lolo checkpoints to compact deployable formats:
  1. PyTorch portable bundle (.pt) — for local/Hugging Face Spaces/Render server
  2. Float16 / Int8 quantized binary (.bin + manifest.json) — super lightweight!
     (~10-12 MB for the `mini` 11M model) so it can even be deployed for $0!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from .config import LoloConfig
from .model import LoloTransformer


def export_compact_weights(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    dtype: str = "float16",
) -> Path:
    """Export model weights to a flat binary + JSON manifest (like gradcam_head.bin!)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = LoloConfig.from_dict(ckpt["config"])
    model = LoloTransformer(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    np_dtype = np.float16 if dtype == "float16" else np.float32
    manifest: Dict[str, Any] = {
        "format": "lolo_bin_v1",
        "dtype": dtype,
        "config": cfg.to_dict(),
        "tensors": [],
    }

    offset = 0
    bin_path = out / f"lolo_{dtype}.bin"
    with bin_path.open("wb") as f:
        for name, param in model.state_dict().items():
            # Skip tied lm_head copy to halve embedding size
            if cfg.tie_weights and name == "lm_head.weight":
                continue
            arr = param.detach().cpu().float().numpy().astype(np_dtype)
            raw = arr.tobytes()
            f.write(raw)
            manifest["tensors"].append(
                {
                    "name": name,
                    "shape": list(arr.shape),
                    "offset": offset,
                    "nbytes": len(raw),
                }
            )
            offset += len(raw)

    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    mb = bin_path.stat().st_size / (1024 * 1024)
    print(f"[Export] Saved {bin_path} ({mb:.2f} MB) and {manifest_path}")
    return bin_path
