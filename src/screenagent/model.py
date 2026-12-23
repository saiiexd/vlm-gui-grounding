"""Loading the vision-language model, with or without the trained adapter.

Terms used here
- VLM (vision-language model): a model that takes an image plus text and writes text.
- LoRA: instead of changing all the model's weights, train small extra matrices
  ("adapters") attached to some layers. The original weights stay frozen.
- 4-bit loading (the "Q" in QLoRA): store the frozen weights in 4 bits each instead
  of 16, which cuts GPU memory roughly to a third. Only needed for the larger model.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from .actions import build_prompt

MODELS = {
    "500m": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    "2.2b": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
}


@dataclass
class Loaded:
    model: torch.nn.Module
    processor: AutoProcessor
    name: str
    image_edge: int


def load(name: str = "500m", *, four_bit: bool = False, image_edge: int | None = None,
         adapter: str | None = None, device: str = "cuda") -> Loaded:
    """Load a base model, optionally in 4-bit, optionally with a trained LoRA adapter."""
    repo = MODELS.get(name, name)
    processor = AutoProcessor.from_pretrained(repo)
    if image_edge:
        # The processor resizes the longest side of the screenshot to this many pixels
        # and cuts it into square tiles. More pixels = small text stays readable,
        # but also more image tokens = more GPU memory.
        processor.image_processor.size = {"longest_edge": image_edge}
    kwargs: dict = {"dtype": torch.bfloat16 if device == "cuda" else torch.float32}
    if four_bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs["device_map"] = {"": 0}
    model = AutoModelForImageTextToText.from_pretrained(repo, low_cpu_mem_usage=True, **kwargs)
    if not four_bit:
        model.to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    edge = processor.image_processor.size["longest_edge"]
    return Loaded(model, processor, repo, edge)


def chat(processor, instruction: str, answer: str | None = None) -> str:
    """Build the chat text for one screenshot + one instruction (+ the answer when training)."""
    messages = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": build_prompt(instruction)}]}]
    if answer is None:
        return processor.apply_chat_template(messages, add_generation_prompt=True)
    messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return processor.apply_chat_template(messages, add_generation_prompt=False)


@torch.inference_mode()
def predict(loaded: Loaded, image: Image.Image, instruction: str, max_new_tokens: int = 24) -> str:
    """Ask the model where to click. Returns its raw text answer."""
    text = chat(loaded.processor, instruction)
    inputs = loaded.processor(text=text, images=[image], return_tensors="pt")
    inputs = {k: v.to(loaded.model.device) for k, v in inputs.items()}
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(loaded.model.dtype)
    # The frozen weights are 16-bit and the adapters 32-bit; autocast lets them mix.
    on_gpu = loaded.model.device.type == "cuda"
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=on_gpu):
        out = loaded.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new = out[0, inputs["input_ids"].shape[1]:]
    return loaded.processor.decode(new, skip_special_tokens=True).strip()
