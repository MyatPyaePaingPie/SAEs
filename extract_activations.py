"""
Phase 1: Extract residual stream activations from Gemma 2 2B.

Uses raw HuggingFace model (NOT TransformerLens) to avoid the memory-hungry
model conversion that OOMs on 8GB VRAM + 8GB RAM systems.

TransformerLens doubles memory during conversion (loads HF model + copies to
its own format). By using the HF model directly with forward hooks, we stay
within ~5.2GB VRAM for the model and have ~2.3GB for activations.

The SAE encoding step (run_sae.py) loads the SAE separately and encodes
the saved activation vectors — it doesn't need the model in memory.
"""

import json
import pickle
import gc
from pathlib import Path
from typing import Optional

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET_LAYERS = [6, 12, 18, 24]


def load_prompts(path: str = "prompts.json") -> list[dict]:
    """Load all prompt sets into flat list."""
    with open(path) as f:
        data = json.load(f)
    prompts = []
    for set_name, texts in data.items():
        for text in texts:
            prompts.append({"prompt": text, "set": set_name})
    return prompts


class ActivationCapture:
    """Lightweight hook: captures one layer's output, moves to CPU immediately."""

    def __init__(self):
        self.activation: Optional[np.ndarray] = None

    def hook_fn(self, module, input, output):
        # Gemma2DecoderLayer output is a tuple: (hidden_states, ...)
        hidden = output[0] if isinstance(output, tuple) else output
        self.activation = hidden.detach().squeeze(0).cpu().float().numpy()

    def clear(self):
        self.activation = None


def extract_single_layer(model, tokenizer, prompts: list[dict], layer: int) -> list[dict]:
    """
    Extract residual stream at one layer using a forward hook on the decoder layer.

    Gemma 2 model structure:
      model.model.layers[N] = Gemma2DecoderLayer
    The output of each decoder layer IS the residual stream at that point.
    """
    target_module = model.model.layers[layer]
    capture = ActivationCapture()
    handle = target_module.register_forward_hook(capture.hook_fn)

    results = []
    total = len(prompts)

    try:
        for i, item in enumerate(prompts):
            inputs = tokenizer(item["prompt"], return_tensors="pt").to(model.device)

            with torch.no_grad():
                model(**inputs)

            act = capture.activation  # (seq_len, 2304) numpy on CPU

            results.append({
                "prompt": item["prompt"],
                "set": item["set"],
                "n_tokens": inputs["input_ids"].shape[1],
                "last_token": act[-1].copy(),
                "mean_pool": act.mean(axis=0),
            })

            capture.clear()
            del inputs
            torch.cuda.empty_cache()

            if (i + 1) % 20 == 0 or (i + 1) == total:
                mem = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
                print(f"    [{i+1}/{total}] GPU: {mem:.1f}GB | {item['prompt'][:50]}...")
    finally:
        handle.remove()

    return results


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        free_mem = torch.cuda.mem_get_info()[0] / 1e9
        print(f"VRAM: {total_mem:.1f}GB total, {free_mem:.1f}GB free")

    prompts = load_prompts()
    print(f"Loaded {len(prompts)} prompts across {len(set(p['set'] for p in prompts))} sets")

    # Load model directly on GPU with device_map to avoid CPU memory doubling
    print("Loading gemma-2-2b in fp16 (direct to GPU)...")
    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b",
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    model.eval()

    n_layers = len(model.model.layers)
    d_model = model.config.hidden_size
    print(f"Model loaded. {n_layers} layers, d_model={d_model}")
    if device == "cuda":
        print(f"VRAM after load: {torch.cuda.memory_allocated()/1e9:.1f}GB")

    # Process one layer at a time
    all_layer_results = {}
    for layer in TARGET_LAYERS:
        print(f"\n  Layer {layer}:")
        all_layer_results[layer] = extract_single_layer(model, tokenizer, prompts, layer)
        gc.collect()
        torch.cuda.empty_cache()

    # Restructure: per-prompt records
    records = []
    for i in range(len(prompts)):
        layer_activations = {}
        for layer in TARGET_LAYERS:
            r = all_layer_results[layer][i]
            layer_activations[layer] = {
                "last_token": r["last_token"],
                "mean_pool": r["mean_pool"],
            }
        records.append({
            "prompt": all_layer_results[TARGET_LAYERS[0]][i]["prompt"],
            "set": all_layer_results[TARGET_LAYERS[0]][i]["set"],
            "n_tokens": all_layer_results[TARGET_LAYERS[0]][i]["n_tokens"],
            "activations": layer_activations,
        })

    output_path = Path("data/activations.pkl")
    with open(output_path, "wb") as f:
        pickle.dump(records, f)

    print(f"\nSaved {len(records)} records to {output_path}")
    print(f"Layers: {TARGET_LAYERS}, d_model={d_model}")


if __name__ == "__main__":
    main()
