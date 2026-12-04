"""Frozen DINOv3 feature extractor."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModel


class DinoV3Embedder:
    """Frozen DINOv3 ViT backbone returning CLS and mean-patch features."""

    def __init__(
        self,
        model_dir: str | Path,
        device: torch.device,
        amp: bool = True,
        amp_dtype: torch.dtype = torch.float16,
    ) -> None:
        self.device = device
        self.amp = amp and device.type == "cuda" and amp_dtype == torch.float16
        self.model = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
        self.model.to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.hidden_size = int(self.model.config.hidden_size)

    @torch.inference_mode()
    def embed(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pixel_values = pixel_values.to(self.device, non_blocking=True)
        if self.amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = self.model(pixel_values=pixel_values)
        else:
            output = self.model(pixel_values=pixel_values)
        hidden = output.last_hidden_state
        cls = hidden[:, 0, :].float()
        # DINOv3 puts `num_register_tokens` register tokens between CLS and the
        # spatial patches. Excluding them keeps "patch mean" meaning what it says.
        start = 1 + int(getattr(self.model.config, "num_register_tokens", 0))
        patch_mean = hidden[:, start:, :].mean(dim=1).float()
        return cls, patch_mean

    @torch.inference_mode()
    def embed_tokens(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the CLS vector and the raw patch tokens.

        DINOv3 prepends one CLS token and ``num_register_tokens`` register
        tokens, so the patch tokens start at index ``1 + registers``. ``embed``
        averages registers together with patches; callers that need spatial
        structure should use this method instead.
        """
        pixel_values = pixel_values.to(self.device, non_blocking=True)
        if self.amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = self.model(pixel_values=pixel_values)
        else:
            output = self.model(pixel_values=pixel_values)
        hidden = output.last_hidden_state
        start = 1 + int(getattr(self.model.config, "num_register_tokens", 0))
        cls = hidden[:, 0, :].float()
        patches = hidden[:, start:, :].float()
        return cls, patches

    def close(self) -> None:
        del self.model
        # Cache release is a courtesy cleanup, not part of the result. On a
        # long run the driver can report a transient CUDA error here after the
        # features were already written and flushed; letting that escape would
        # fail an otherwise complete extraction.
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except RuntimeError as error:
            print(f"warning: CUDA cache cleanup skipped ({error})", flush=True)
