"""Shared OpenVLA-OFT forward: last-token hidden state, optional previous frame."""

from __future__ import annotations

import torch

EMPTY_TOKEN_ID = 29871


def encode_prompt(processor, instruction: str, device: str):
    prompt = f"In: What action should the robot take to {instruction}?\nOut:"
    encoded = processor.tokenizer(prompt, add_special_tokens=True, return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    if int(input_ids[0, -1]) != EMPTY_TOKEN_ID:
        pad_ids = torch.tensor([[EMPTY_TOKEN_ID]], dtype=input_ids.dtype)
        pad_mask = torch.ones((1, 1), dtype=attention_mask.dtype)
        input_ids = torch.cat([input_ids, pad_ids], dim=1)
        attention_mask = torch.cat([attention_mask, pad_mask], dim=1)
    return input_ids.to(device), attention_mask.to(device)


def encode_image(processor, image, device: str) -> torch.Tensor:
    pixels = processor.image_processor(image, return_tensors="pt")["pixel_values"]
    return pixels.to(device=device, dtype=torch.bfloat16)


def _vlm_parts(model):
    vlm = model
    if hasattr(model, "get_base_model"):
        try:
            vlm = model.get_base_model()
        except Exception:
            vlm = getattr(model, "model", model)
    if hasattr(vlm, "model") and hasattr(vlm.model, "vision_backbone"):
        vlm = vlm.model
    vision = vlm.vision_backbone
    projector = vlm.projector
    embed = vlm.get_input_embeddings()
    language_model = getattr(model, "language_model", None) or vlm.language_model
    return vision, projector, embed, language_model


def last_hidden(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pixel_now: torch.Tensor,
    pixel_prev: torch.Tensor | None = None,
) -> torch.Tensor:
    vision, projector, embed, language_model = _vlm_parts(model)
    if pixel_prev is None:
        patches = projector(vision(pixel_now))
        bos = embed(input_ids)[:, :1, :]
        rest = embed(input_ids)[:, 1:, :]
        inputs_embeds = torch.cat([bos, patches, rest], dim=1)
        patch_mask = torch.ones(
            patches.shape[:2], dtype=attention_mask.dtype, device=attention_mask.device
        )
        attn = torch.cat([attention_mask[:, :1], patch_mask, attention_mask[:, 1:]], dim=1)
    else:
        stacked = torch.cat([pixel_prev, pixel_now], dim=0)
        patches = projector(vision(stacked))
        patches_prev, patches_now = patches[:1], patches[1:]
        bos = embed(input_ids)[:, :1, :]
        rest = embed(input_ids)[:, 1:, :]
        inputs_embeds = torch.cat([bos, patches_prev, patches_now, rest], dim=1)
        ones_prev = torch.ones(
            patches_prev.shape[:2], dtype=attention_mask.dtype, device=attention_mask.device
        )
        ones_now = torch.ones(
            patches_now.shape[:2], dtype=attention_mask.dtype, device=attention_mask.device
        )
        attn = torch.cat(
            [attention_mask[:, :1], ones_prev, ones_now, attention_mask[:, 1:]], dim=1
        )
    output = language_model(
        inputs_embeds=inputs_embeds,
        attention_mask=attn,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
    return output.hidden_states[-1][:, -1, :]
