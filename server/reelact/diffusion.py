"""SD-Turbo image generation/inpainting used for keyframes and background plates."""
import cv2
import numpy as np
import torch
from PIL import Image

from . import config, runtime
from .runtime import DEVICE

def _load():
    # The concrete class avoids AutoPipeline, which imports every pipeline and fails on torch 2.16.
    from diffusers import StableDiffusionPipeline
    name = config.MODELS["diffusion"]
    try:
        base = StableDiffusionPipeline.from_pretrained(name, torch_dtype=torch.float16, variant="fp16",
                                                       safety_checker=None, requires_safety_checker=False)
    except (OSError, ValueError):
        base = StableDiffusionPipeline.from_pretrained(name, torch_dtype=torch.float16,
                                                       safety_checker=None, requires_safety_checker=False)
    base = base.to(DEVICE)
    base.vae.to(torch.float32)  # float16 VAE decode can produce NaNs on MPS
    return base


def _embeds(pipe, prompt):
    return pipe.encode_prompt(prompt, DEVICE, 1, False)[0]


def _decode(pipe, latents):
    latents = latents.to(torch.float32) / pipe.vae.config.scaling_factor
    image = pipe.vae.decode(latents, return_dict=False)[0]
    array = ((image[0].permute(1, 2, 0) / 2 + 0.5).clamp(0, 1) * 255).round().cpu().numpy()
    return array.astype(np.uint8)


def _encode(pipe, image, generator):
    x = torch.from_numpy(image.copy()).permute(2, 0, 1)[None].float().to(DEVICE) / 127.5 - 1
    dist = pipe.vae.encode(x).latent_dist
    return (dist.mode() * pipe.vae.config.scaling_factor).to(torch.float16)


def _denoise(prompt, size, seed, steps, init=None, strength=1.0, mask=None):
    """Few-step SD-Turbo sampler with optional img2img init and latent mask blending."""
    pipe = runtime.get("diffusion", _load)
    width, height = size
    generator = torch.Generator("cpu").manual_seed(seed)
    noise = torch.randn((1, 4, height // 8, width // 8), generator=generator).to(DEVICE, torch.float16)
    embeds = _embeds(pipe, prompt)
    pipe.scheduler.set_timesteps(steps, device=DEVICE)
    timesteps = pipe.scheduler.timesteps
    first = 0 if init is None else max(0, steps - max(1, int(round(steps * strength))))
    timesteps = timesteps[first:]
    pipe.scheduler.set_begin_index(first)
    original = None if init is None else _encode(pipe, init, generator)
    if original is None:
        latents = noise * pipe.scheduler.init_noise_sigma
    else:
        latents = pipe.scheduler.add_noise(original, noise, timesteps[:1])
    latent_mask = None
    if mask is not None:
        small = cv2.resize(mask.astype(np.float32), (width // 8, height // 8), interpolation=cv2.INTER_AREA)
        latent_mask = torch.from_numpy((small > 0.05).astype(np.float32))[None, None].to(DEVICE, torch.float16)
    for i, t in enumerate(timesteps):
        model_input = pipe.scheduler.scale_model_input(latents, t)
        pred = pipe.unet(model_input, t, encoder_hidden_states=embeds, return_dict=False)[0]
        latents = pipe.scheduler.step(pred, t, latents, generator=generator, return_dict=False)[0]
        if latent_mask is not None:
            keep = original if i == len(timesteps) - 1 else pipe.scheduler.add_noise(original, noise, timesteps[i + 1:i + 2])
            latents = latent_mask * latents + (1 - latent_mask) * keep
    return _decode(pipe, latents)


def generate(prompt, width, height, seed=0, steps=2):
    scale = 768 / max(width, height)
    w, h = max(256, int(width * scale) // 8 * 8), max(256, int(height * scale) // 8 * 8)
    with runtime.lock, torch.inference_mode(), runtime.timed("generation"):
        image = _denoise(prompt, (w, h), seed, steps)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC)


def img2img(image, prompt, strength=0.5, seed=0, steps=4):
    height, width = image.shape[:2]
    scale = 640 / max(width, height)
    w, h = int(width * scale) // 8 * 8, int(height * scale) // 8 * 8
    small = cv2.resize(np.ascontiguousarray(image), (w, h), interpolation=cv2.INTER_AREA)
    with runtime.lock, torch.inference_mode(), runtime.timed("generation"):
        result = _denoise(prompt, (w, h), seed, steps, init=small, strength=strength)
    return cv2.resize(result, (width, height), interpolation=cv2.INTER_CUBIC)


def inpaint(image, mask, prompt, strength=0.9, seed=0, steps=4):
    """Regenerate the masked region, working on a square crop around it at 512 px."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("The mask is empty on the keyframe.")
    h, w = mask.shape
    side = int(max(xs.max() - xs.min(), ys.max() - ys.min()) * 1.5) + 32
    cw, ch = min(side, w), min(side, h)
    x0 = int(np.clip((xs.min() + xs.max()) // 2 - cw // 2, 0, w - cw))
    y0 = int(np.clip((ys.min() + ys.max()) // 2 - ch // 2, 0, h - ch))
    crop = np.ascontiguousarray(image[y0:y0 + ch, x0:x0 + cw])
    crop_mask = cv2.dilate(mask[y0:y0 + ch, x0:x0 + cw].astype(np.uint8), np.ones((7, 7)))
    scale = 512 / max(cw, ch)
    tw, th = max(256, int(cw * scale) // 8 * 8), max(256, int(ch * scale) // 8 * 8)
    big = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_CUBIC)
    big_mask = cv2.resize(crop_mask, (tw, th), interpolation=cv2.INTER_NEAREST)
    with runtime.lock, torch.inference_mode(), runtime.timed("generation"):
        result = _denoise(prompt, (tw, th), seed, steps, init=big, strength=strength, mask=big_mask)
    result = cv2.resize(result, (cw, ch), interpolation=cv2.INTER_AREA)
    soft = cv2.GaussianBlur(crop_mask.astype(np.float32), (0, 0), 2)[..., None]
    out = np.ascontiguousarray(image).copy()
    out[y0:y0 + ch, x0:x0 + cw] = (soft * result + (1 - soft) * crop).astype(np.uint8)
    return out


def outpaint(canvas, hole, prompt, seed=0):
    """Fill `hole` (bool) around existing content, processing the whole canvas."""
    height, width = hole.shape
    scale = 768 / max(width, height)
    w, h = int(width * scale) // 8 * 8, int(height * scale) // 8 * 8
    start = cv2.inpaint(np.ascontiguousarray(canvas), hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    start = cv2.GaussianBlur(start, (0, 0), 6)
    start[~hole] = canvas[~hole]
    small = cv2.resize(start, (w, h), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(hole.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    with runtime.lock, torch.inference_mode(), runtime.timed("generation"):
        result = _denoise(prompt, (w, h), seed, 8, init=small, strength=0.9, mask=mask)
    result = cv2.resize(result, (width, height), interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(cv2.dilate(hole.astype(np.uint8), np.ones((9, 9))).astype(np.float32), (0, 0), 4)[..., None]
    return (soft * result + (1 - soft) * canvas).astype(np.uint8)
