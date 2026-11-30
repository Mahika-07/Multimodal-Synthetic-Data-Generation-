"""The reference HF wrappers (HFDinoEncoder, KandinskyDecoder) on TINY RANDOMLY INITIALISED transformers / diffusers components, built
offline the way diffusers' own tests build Kandinsky 2.2. This exercises the wrappers' real code paths (processors, CLIP image embeddings,
zero embedding, KandinskyV22Pipeline call, per-image seeding, export resize). It does NOT test the pretrained models."""
import numpy as np
import pytest
import torch

from fair_private_synthetic_images import FairSyntheticGenerator, GenerationConfig, HFDinoEncoder, KandinskyDecoder, PrivacyConfig
from fair_private_synthetic_images.toy import make_identity_dataset


def tiny_kandinsky(seed=0):
    from diffusers import DDIMScheduler, KandinskyV22Pipeline, UNet2DConditionModel, VQModel
    from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        unet = UNet2DConditionModel(in_channels=4, out_channels=8, addition_embed_type="image",
                                    down_block_types=("ResnetDownsampleBlock2D", "SimpleCrossAttnDownBlock2D"),
                                    up_block_types=("SimpleCrossAttnUpBlock2D", "ResnetUpsampleBlock2D"), mid_block_type="UNetMidBlock2DSimpleCrossAttn",
                                    block_out_channels=(32, 64), layers_per_block=1, encoder_hid_dim=32, encoder_hid_dim_type="image_proj",
                                    cross_attention_dim=100, attention_head_dim=4, resnet_time_scale_shift="scale_shift", class_embed_type=None)
        movq = VQModel(block_out_channels=[32, 64], down_block_types=["DownEncoderBlock2D", "AttnDownEncoderBlock2D"], in_channels=3, latent_channels=4,
                       layers_per_block=1, norm_num_groups=8, norm_type="spatial", num_vq_embeddings=12, out_channels=3,
                       up_block_types=["AttnUpDecoderBlock2D", "UpDecoderBlock2D"], vq_embed_dim=4)
        clip = CLIPVisionModelWithProjection(CLIPVisionConfig(hidden_size=32, projection_dim=32, num_hidden_layers=1, num_attention_heads=4,
                                                              image_size=32, patch_size=4, intermediate_size=37))
    sched = DDIMScheduler(num_train_timesteps=1000, beta_schedule="linear", beta_start=0.00085, beta_end=0.012, clip_sample=False,
                          set_alpha_to_one=False, steps_offset=1, prediction_type="epsilon", thresholding=False)
    return KandinskyDecoder(pipe=KandinskyV22Pipeline(unet=unet, scheduler=sched, movq=movq), image_encoder=clip,
                            image_processor=CLIPImageProcessor(crop_size=32, size=32), gen_size=64, num_inference_steps=2, export_size=32, device="cpu")


def tiny_dino(seed=0):
    from transformers import BitImageProcessor, Dinov2Config, Dinov2Model
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        m = Dinov2Model(Dinov2Config(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, image_size=32, patch_size=8, intermediate_size=32))
    return HFDinoEncoder(model=m, processor=BitImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}))


def test_kandinsky_wrapper_embed_zero_decode_and_per_image_seeds():
    dec = tiny_kandinsky()
    u8 = torch.randint(0, 255, (4, 3, 40, 40), dtype=torch.uint8)
    e = dec.embed(u8)
    assert e.shape == (4, 32) and dec.zero_embedding().shape == (1, 32) and dec.embed_dim == 32 and dec.output_resolution == 32
    a, b, c = dec.decode(e, [1, 2, 3, 4]), dec.decode(e, [1, 2, 3, 4]), dec.decode(e, [9, 2, 3, 4])
    assert a.shape == (4, 3, 32, 32) and a.dtype == torch.uint8 and torch.equal(a, b)
    assert torch.equal(a[1:], c[1:]) and not torch.equal(a[0], c[0])          # one generator per image: seeds are independent
    assert dec.spec()["class"] == "KandinskyDecoder" and dec.spec()["prior_repo"] == "custom"


def test_dino_wrapper_concatenates_cls_and_mean_patch():
    enc = tiny_dino()
    u8 = torch.randint(0, 255, (3, 3, 48, 48), dtype=torch.uint8)
    f = enc.encode(u8)
    assert f.shape == (3, 32) and enc.dim == 32
    from PIL import Image
    px = enc.processor(images=[Image.fromarray(x.permute(1, 2, 0).numpy()) for x in u8], return_tensors="pt")["pixel_values"]
    with torch.no_grad():
        h = enc.model(pixel_values=px).last_hidden_state
    assert torch.allclose(f, torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))


def test_privacy_mode_end_to_end_through_the_hf_wrappers(tmp_path):
    ds = make_identity_dataset(n_ids=12, per_id=6)
    g = FairSyntheticGenerator("privacy", ds, privacy=PrivacyConfig(epochs=3, batch=32, min_group_size=2, image_resolution=32, device="cpu"),
                               semantic_encoder=tiny_dino(), decoder=tiny_kandinsky(), device="cpu")
    g.fit()
    imgs, meta = g.generate(GenerationConfig(num_images=6, seed=0))
    assert imgs.shape == (6, 3, 32, 32) and "source_id" not in meta.columns
    g.save(str(tmp_path / "ck"))
    g2 = FairSyntheticGenerator.load(str(tmp_path / "ck"), semantic_encoder=tiny_dino(), decoder=tiny_kandinsky(), device="cpu")
    assert torch.equal(g2.generate(GenerationConfig(num_images=6, seed=0))[0], imgs)
