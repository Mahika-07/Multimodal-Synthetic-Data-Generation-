"""Pluggable frozen encoders and decoders.

Three roles, three interfaces. They are NOT interchangeable, because the notebooks pool and preprocess differently:

  FeatureExtractor    fairness stack: [semantic vector | flattened image-autoencoder latent], plus decode_latents for the trained
                      latent diffusion.            Reference: HFDualStreamExtractor = DINOv2 CLS (own 224-px resize) + SD-VAE.
  ImageEncoder        privacy stack: one feature vector per image (input of the latent splitter).
                      Reference: HFDinoEncoder = DINOv2 [CLS | mean patch token] with the model's own image processor.
  ConditionalDecoder  privacy stack: a FROZEN pretrained generator conditioned on an image embedding, plus the encoder that
                      produced that embedding space.   Reference: KandinskyDecoder = Kandinsky 2.2 decoder + the prior's CLIP image encoder.

Domain compatibility (read before using a new image domain): the privacy stack does not train its generator. It can only produce
images the frozen decoder can already draw from an embedding. Check the "decoder ceiling" (`FairSyntheticGenerator.oracle_check`: decode
the real embeddings of held-out images, no privacy model in between) before trusting anything downstream. The ISIC notebook is the
cautionary example: label preservation on its private images was near chance. The fairness stack trains its UNet from scratch,
but its autoencoder (SD-VAE by default) still has to reconstruct your domain; check `extractor.decode_latents(extractor.encode_latents(x))`.

``transformers`` / ``diffusers`` are imported lazily inside constructors. Nothing is downloaded unless you construct a reference
implementation WITHOUT passing already-loaded modules.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _hf_dtype_kwargs(dtype):
    """Same helper as the privacy notebooks: transformers >= 4.56 renamed ``torch_dtype`` to ``dtype``."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def _to_pils(u8: torch.Tensor):
    from PIL import Image
    return [Image.fromarray(x.permute(1, 2, 0).cpu().numpy()) for x in u8]


# ================================================================================================ fairness stack
class FeatureExtractor(nn.Module):
    """Frozen two-stream extractor of the fairness stack. Subclass to use other backbones.

    Set ``semantic_dim``, ``latent_channels``, ``latent_downsample`` and implement ``semantic(x01)`` -> (B, semantic_dim),
    ``encode_latents(x01)`` -> (B, C, H/ds, W/ds) (deterministic, ~unit variance), ``decode_latents(lat)`` -> images in [-1, 1], ``spec()``.
    """
    semantic_dim: int
    latent_channels: int
    latent_downsample: int

    def semantic(self, x01: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def encode_latents(self, x01: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def decode_latents(self, lat: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def spec(self) -> dict:  # pragma: no cover - interface
        raise NotImplementedError

    def feature_dim(self, feature_resolution: int) -> int:
        side = feature_resolution // self.latent_downsample
        return self.semantic_dim + self.latent_channels * side * side

    @torch.no_grad()
    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.semantic(x01).float(), self.encode_latents(x01).float().flatten(1)], dim=1)


class HFDualStreamExtractor(FeatureExtractor):
    """SD-VAE latent + DINOv2 CLS token (fairness notebook). ``HFDualStreamExtractor()`` downloads ``stabilityai/sd-vae-ft-mse`` and
    ``facebook/dinov2-base``; pass ``vae=`` / ``dino=`` to use already-loaded modules (nothing is downloaded then)."""

    def __init__(self, vae: Optional[nn.Module] = None, dino: Optional[nn.Module] = None,
                 vae_id: str = "stabilityai/sd-vae-ft-mse", dino_id: str = "facebook/dinov2-base"):
        super().__init__()
        self._custom = vae is not None or dino is not None
        if vae is None:
            from diffusers import AutoencoderKL
            vae = AutoencoderKL.from_pretrained(vae_id)
        if dino is None:
            from transformers import AutoModel
            dino = AutoModel.from_pretrained(dino_id)
        self.vae, self.dino = vae, dino
        self.vae_id, self.dino_id = (vae_id, dino_id) if not self._custom else ("custom", "custom")
        self.register_buffer("in_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("in_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.semantic_dim = int(dino.config.hidden_size)
        self.latent_channels = int(vae.config.latent_channels)
        self.latent_downsample = 2 ** (len(vae.config.block_out_channels) - 1)
        self.scale = float(vae.config.scaling_factor)
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def semantic(self, x01):
        return self.dino(pixel_values=(x01 - self.in_mean) / self.in_std).last_hidden_state[:, 0]

    @torch.no_grad()
    def encode_latents(self, x01):
        return self.vae.encode(x01 * 2 - 1).latent_dist.mode() * self.scale

    @torch.no_grad()
    def decode_latents(self, lat):
        return self.vae.decode(lat / self.scale).sample

    def spec(self) -> dict:
        return {"class": "HFDualStreamExtractor", "vae_id": self.vae_id, "dino_id": self.dino_id, "semantic_dim": self.semantic_dim,
                "latent_channels": self.latent_channels, "latent_downsample": self.latent_downsample, "scale": round(self.scale, 6)}


# ================================================================================================ privacy stack: semantic encoder
class ImageEncoder(nn.Module):
    """Frozen image -> vector encoder. Implement ``encode(u8)`` ((N,3,H,W) uint8 -> (N, dim) float, on CPU) and ``spec()``; set ``dim``."""
    dim: int

    def encode(self, u8: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def spec(self) -> dict:  # pragma: no cover - interface
        raise NotImplementedError


class HFDinoEncoder(ImageEncoder):
    """Z_raw = [CLS token, mean patch token] of DINOv2 with its own AutoImageProcessor (privacy notebooks' ``dino_encode``).

    ``HFDinoEncoder()`` downloads ``facebook/dinov2-base``. Pass ``model=`` and ``processor=`` to use loaded / local / test modules."""

    def __init__(self, model: Optional[nn.Module] = None, processor=None, model_id: str = "facebook/dinov2-base", batch: int = 32):
        super().__init__()
        self._custom = model is not None
        self._dtype = None
        if processor is None:
            from transformers import AutoImageProcessor
            processor = AutoImageProcessor.from_pretrained(model_id)
        if model is None:
            from transformers import AutoModel
            self._dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            model = AutoModel.from_pretrained(model_id, **_hf_dtype_kwargs(self._dtype))
        self.model, self.processor, self.batch = model.eval().requires_grad_(False), processor, batch
        self.model_id = "custom" if self._custom else model_id
        self.dim = 2 * int(model.config.hidden_size)

    @torch.no_grad()
    def encode(self, u8: torch.Tensor) -> torch.Tensor:
        dev = next(self.model.parameters()).device
        dt = next(self.model.parameters()).dtype
        out = []
        pils = _to_pils(u8)
        for i in range(0, len(pils), self.batch):
            px = self.processor(images=pils[i:i + self.batch], return_tensors="pt")["pixel_values"].to(dev, dt)
            h = self.model(pixel_values=px).last_hidden_state.float()
            out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1).cpu())
        return torch.cat(out) if out else torch.zeros(0, self.dim)

    def spec(self) -> dict:
        return {"class": "HFDinoEncoder", "model_id": self.model_id, "dim": self.dim}


# ================================================================================================ privacy stack: frozen decoder
class ConditionalDecoder(nn.Module):
    """Frozen generator conditioned on an image embedding, plus the encoder of that embedding space.

    Implement ``embed(u8)`` -> (N, embed_dim) (the decoder's OWN image encoder, e.g. CLIP), ``zero_embedding()`` -> (1, embed_dim)
    (unconditional / negative embedding for guidance), ``decode(cond, seeds)`` -> uint8 (N,3,R,R) with one integer seed per image,
    ``spec()``; set ``embed_dim`` and ``output_resolution``."""
    embed_dim: int
    output_resolution: int

    def embed(self, u8: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def zero_embedding(self) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def decode(self, cond: torch.Tensor, seeds: Sequence[int]) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def spec(self) -> dict:  # pragma: no cover - interface
        raise NotImplementedError


class KandinskyDecoder(ConditionalDecoder):
    """Kandinsky 2.2 decoder (frozen) + the Kandinsky 2.2 prior's CLIP image encoder, exactly as in both privacy notebooks:
    DDIM scheduler without ``variance_type``, black-image CLIP embedding as the negative embedding, output in [0, 1] -> uint8.

    Defaults: 512 px, 30 steps, guidance 4.0 (CelebA notebook); the ISIC notebook used 20 steps and ``export_size=256``.
    Per-image seeds follow the ISIC notebook (one generator per image); the CelebA notebook seeded one generator per batch.
    Downloads ~5 GB from the hub unless you pass ``pipe=``, ``image_encoder=`` and ``image_processor=``. Realistic only on a GPU."""

    def __init__(self, prior_repo: str = "kandinsky-community/kandinsky-2-2-prior",
                 decoder_repo: str = "kandinsky-community/kandinsky-2-2-decoder", gen_size: int = 512, num_inference_steps: int = 30,
                 guidance_scale: float = 4.0, gen_batch: int = 4, export_size: Optional[int] = None, pipe=None, image_encoder=None,
                 image_processor=None, device: Optional[str] = None):
        super().__init__()
        self.device_ = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype_ = torch.float16 if self.device_.type == "cuda" else torch.float32
        self._custom = pipe is not None or image_encoder is not None
        if image_processor is None or image_encoder is None:
            from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
            image_processor = image_processor or CLIPImageProcessor.from_pretrained(prior_repo, subfolder="image_processor")
            image_encoder = image_encoder or CLIPVisionModelWithProjection.from_pretrained(prior_repo, subfolder="image_encoder",
                                                                                           **_hf_dtype_kwargs(self.dtype_))
        self.image_processor, self.image_encoder = image_processor, image_encoder.to(self.device_).eval().requires_grad_(False)
        self._pipe = pipe
        if pipe is not None:   # a supplied pipeline keeps its own scheduler (the DDIM swap is applied only to the pipeline built here)
            pipe.set_progress_bar_config(disable=True)
        self.prior_repo, self.decoder_repo = ("custom", "custom") if self._custom else (prior_repo, decoder_repo)
        self._decoder_repo_load = decoder_repo
        self.gen_size, self.steps, self.guidance, self.gen_batch, self.export_size = gen_size, num_inference_steps, guidance_scale, gen_batch, export_size
        self.embed_dim = int(self.image_encoder.config.projection_dim)
        self.output_resolution = int(export_size or gen_size)

    @property
    def pipe(self):
        if self._pipe is None:
            from diffusers import DDIMScheduler, KandinskyV22Pipeline
            pipe = KandinskyV22Pipeline.from_pretrained(self._decoder_repo_load, torch_dtype=self.dtype_).to(self.device_)
            cfg = dict(pipe.scheduler.config)
            cfg.pop("variance_type", None)   # otherwise the 8-channel "learned_range" UNet output reaches the 4-channel DDIM update
            pipe.scheduler = DDIMScheduler.from_config(cfg)
            pipe.set_progress_bar_config(disable=True)
            self._pipe = pipe
        return self._pipe

    @torch.no_grad()
    def embed(self, u8: torch.Tensor) -> torch.Tensor:
        out = []
        pils = _to_pils(u8)
        for i in range(0, len(pils), 32):
            px = self.image_processor(images=pils[i:i + 32], return_tensors="pt")["pixel_values"].to(self.device_, self.image_encoder.dtype)
            out.append(self.image_encoder(pixel_values=px).image_embeds.float().cpu())
        return torch.cat(out) if out else torch.zeros(0, self.embed_dim)

    @torch.no_grad()
    def zero_embedding(self) -> torch.Tensor:
        size = self.image_encoder.config.image_size
        px = torch.zeros(1, 3, size, size, device=self.device_, dtype=self.image_encoder.dtype)
        return self.image_encoder(pixel_values=px).image_embeds.float().cpu()

    @torch.no_grad()
    def decode(self, cond: torch.Tensor, seeds: Sequence[int]) -> torch.Tensor:
        from PIL import Image
        cond = torch.as_tensor(cond, dtype=torch.float32)
        zero = self.zero_embedding()
        imgs: List[torch.Tensor] = []
        for i in range(0, len(cond), self.gen_batch):
            emb = cond[i:i + self.gen_batch].to(self.device_, self.dtype_)
            neg = zero.repeat(len(emb), 1).to(self.device_, self.dtype_)
            gens = [torch.Generator(device="cpu").manual_seed(int(s)) for s in seeds[i:i + len(emb)]]
            out = self.pipe(image_embeds=emb, negative_image_embeds=neg, height=self.gen_size, width=self.gen_size,
                            num_inference_steps=self.steps, guidance_scale=self.guidance, generator=gens, output_type="np").images
            for x in out:
                im = Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8))
                if self.export_size:
                    im = im.resize((self.export_size, self.export_size), Image.LANCZOS)
                imgs.append(torch.from_numpy(np.array(im)).permute(2, 0, 1))
        return torch.stack(imgs) if imgs else torch.zeros(0, 3, self.output_resolution, self.output_resolution, dtype=torch.uint8)

    def spec(self) -> dict:
        return {"class": "KandinskyDecoder", "prior_repo": self.prior_repo, "decoder_repo": self.decoder_repo, "embed_dim": self.embed_dim,
                "gen_size": self.gen_size, "steps": self.steps, "guidance": self.guidance, "export_size": self.export_size}


# ================================================================================================ independent evaluation features
class TorchvisionResNetEmbedder:
    """ImageNet ResNet-50 penultimate features (ISIC notebook's re-identification attacker backbone; a DIFFERENT backbone from the
    generator's DINOv2 / CLIP). Callable: uint8 (N,3,H,W) -> numpy (N, 2048). Downloads torchvision weights on construction."""

    def __init__(self, device: Optional[str] = None, batch: int = 32):
        from torchvision.models import ResNet50_Weights, resnet50
        w = ResNet50_Weights.IMAGENET1K_V2
        self.net = resnet50(weights=w)
        self.net.fc = nn.Identity()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = self.net.eval().to(self.device)
        self.tf, self.batch = w.transforms(), batch

    @torch.no_grad()
    def __call__(self, u8: torch.Tensor) -> np.ndarray:
        out = []
        for im in range(0, len(u8), self.batch):
            x = torch.stack([self.tf(p) for p in _to_pils(u8[im:im + self.batch])]).to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                out.append(self.net(x).float().cpu())
        return torch.cat(out).numpy()
