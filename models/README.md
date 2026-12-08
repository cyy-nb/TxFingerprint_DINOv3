# DINOv3 backbone

The detector uses the gated Hugging Face checkpoint
`facebook/dinov3-vits16-pretrain-lvd1689m`. Model weights are intentionally not
committed to Git.

1. Accept the DINOv3 license on the model page.
2. Authenticate with `hf auth login` or set `HF_TOKEN`.
3. Download into the expected local directory:

```powershell
python scripts/common/download_backbone.py
```

Run it from the repository root with the project environment active. The download
is about 86 MB. The model card and upstream license are included in
`facebook/dinov3-vits16-pretrain-lvd1689m/`; review them before redistribution or
commercial use.

If the download fails, check that your Hugging Face account has been granted
access to the model page. The gated approval is per account and cannot be
automated.
