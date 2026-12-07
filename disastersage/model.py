"""Transformers inference for the unchanged Qwen2.5-VL-compatible weights."""

import time
from pathlib import Path

from . import DEFAULT_MODEL, DEFAULT_REVISION


class DisasterSAGE:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        revision: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        attention: str = "sdpa",
        local_files_only: bool = False,
    ):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        if dtype not in {"auto", "float16", "bfloat16", "float32"}:
            raise ValueError(f"Unsupported dtype: {dtype}")
        if device == "cpu" and dtype == "auto":
            dtype = "float32"
        if device == "auto" and not torch.cuda.is_available():
            device = "cpu"
            dtype = "float32" if dtype == "auto" else dtype
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled PyTorch build or select --device cpu.")
        if device == "cpu" and dtype != "float32":
            raise ValueError("CPU inference requires --dtype float32 (or auto)")
        revision = revision or (DEFAULT_REVISION if model == DEFAULT_MODEL else None)
        kwargs = {"revision": revision, "local_files_only": local_files_only}
        self.processor = AutoProcessor.from_pretrained(model, **kwargs)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model,
            torch_dtype="auto" if dtype == "auto" else getattr(torch, dtype),
            device_map="auto" if device == "auto" else {"": device},
            attn_implementation=attention,
            **kwargs,
        ).eval()
        self.device = self.model.get_input_embeddings().weight.device
        self.dtype = self.model.dtype
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision

    def generate(self, prompt: str, images: list[Path], max_new_tokens: int = 256) -> dict:
        import torch
        from PIL import Image
        from qwen_vl_utils import process_vision_info

        if not images or max_new_tokens < 1:
            raise ValueError("At least one image and a positive max_new_tokens are required")
        opened = []
        started = time.monotonic()
        try:
            for path in images:
                with Image.open(path) as image:
                    opened.append(image.convert("RGB"))
            content = [{"type": "image", "image": image} for image in opened]
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, _ = process_vision_info(messages)
            inputs = self.processor(text=[text], images=image_inputs, padding=True, return_tensors="pt")
            for name, value in inputs.items():
                if isinstance(value, torch.Tensor):
                    inputs[name] = value.to(
                        device=self.device,
                        dtype=self.dtype if value.is_floating_point() else value.dtype,
                    )
            with torch.inference_mode():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                )
            generated = output[0, inputs["input_ids"].shape[-1]:]
            response = self.processor.decode(generated, skip_special_tokens=True).strip()
            return {
                "prediction": response,
                "input_tokens": int(inputs["input_ids"].shape[-1]),
                "generated_tokens": int(generated.numel()),
                "reached_token_limit": int(generated.numel()) >= max_new_tokens,
                "seconds": round(time.monotonic() - started, 3),
            }
        finally:
            for image in opened:
                image.close()
