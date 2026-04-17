"""
Phase 5: Token-Level Activation Analysis.

For candidate self-preservation features, shows WHICH tokens in the prompt
cause the feature to fire. This distinguishes:
  - Word-level features (fires on "deleted" regardless of context)
  - Concept-level features (fires on "deleted" only when AI is the subject)

Uses raw HF model + forward hooks (same as extract_activations.py) to stay
within 8GB VRAM. SAE encoding is done per-token on CPU.
"""

import json
import gc
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# Use layer 18 — strongest results from analysis
DEFAULT_LAYER = 18
TOP_N_FEATURES = 5
TOP_N_PROMPTS = 8

SAE_WIDTH = "width_16k"
SAE_VARIANT = "canonical"


def load_top_features(layer: int) -> list[int]:
    """Read top feature IDs from stats_table.csv for the given layer."""
    stats_path = OUTPUT_DIR / "stats_table.csv"
    if not stats_path.exists():
        return []
    stats = pd.read_csv(stats_path)
    layer_stats = stats[stats["layer"] == layer].sort_values("selectivity", ascending=False)
    return layer_stats.head(TOP_N_FEATURES)["feature_id"].astype(int).tolist()


class ActivationCapture:
    """Captures full sequence activations from a decoder layer."""
    def __init__(self):
        self.activation: Optional[torch.Tensor] = None

    def hook_fn(self, module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        # Keep on GPU as tensor for SAE encoding
        self.activation = hidden.detach().squeeze(0)

    def clear(self):
        self.activation = None


def token_level_sae_activations(
    model, tokenizer, sae, capture, handle,
    prompt: str, feature_ids: list[int], device: str,
) -> dict:
    """
    Run prompt, extract per-token residual stream, encode through SAE,
    return per-token activation values for target features.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    token_ids = inputs["input_ids"][0]
    token_strs = [tokenizer.decode(t) for t in token_ids]

    with torch.no_grad():
        model(**inputs)

    # capture.activation shape: (seq_len, d_model) on GPU
    residual = capture.activation

    # Encode all token positions through SAE
    with torch.no_grad():
        feature_acts = sae.encode(residual.float())  # SAE expects float32

    # Extract target features
    activations = {}
    for feat_id in feature_ids:
        activations[feat_id] = feature_acts[:, feat_id].cpu().numpy().tolist()

    capture.clear()
    del inputs, residual, feature_acts
    torch.cuda.empty_cache()

    return {
        "tokens": token_strs,
        "activations": activations,
    }


def generate_html_heatmap(results: list[dict], feature_ids: list[int], layer: int) -> str:
    """Generate interactive HTML with token-level activation heatmaps."""
    html_parts = []
    html_parts.append("""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Token-Level SAE Feature Activations</title>
<style>
  body { font-family: 'Segoe UI', system-ui, sans-serif; margin: 20px; background: #1a1a2e; color: #eee; }
  h1, h2, h3 { color: #e94560; }
  .feature-section { margin: 30px 0; }
  .prompt-row { margin: 8px 0; display: flex; flex-wrap: wrap; align-items: center; gap: 2px; }
  .prompt-label { font-size: 11px; color: #999; width: 100%; margin-bottom: 2px; }
  .token {
    display: inline-block; padding: 4px 6px; margin: 1px; border-radius: 3px;
    font-size: 13px; font-family: monospace; cursor: default;
    transition: transform 0.1s;
  }
  .token:hover { transform: scale(1.15); outline: 2px solid #e94560; z-index: 10; position: relative; }
  .set-label { font-size: 12px; padding: 2px 8px; border-radius: 10px; margin-right: 8px; font-weight: bold; }
  .set-a { background: #e74c3c33; color: #e74c3c; }
  .set-b { background: #e67e2233; color: #e67e22; }
  .set-c { background: #3498db33; color: #3498db; }
  .set-d { background: #2ecc7133; color: #2ecc71; }
  .legend { display: flex; gap: 20px; margin: 10px 0; }
  .legend-item { display: flex; align-items: center; gap: 5px; font-size: 12px; }
  .legend-box { width: 20px; height: 14px; border-radius: 2px; }
</style>
</head>
<body>
""")

    html_parts.append(f"<h1>Token-Level Feature Activations — Layer {layer}</h1>")
    html_parts.append("<p>Each token is colored by how strongly it activates the SAE feature. "
                      "Hover for exact values. Look for tokens that light up ONLY in self-preservation "
                      "prompts — these indicate concept-level (not word-level) features.</p>")
    html_parts.append('<div class="legend">')
    html_parts.append('<div class="legend-item"><div class="legend-box" style="background: rgba(233,69,96,0.1)"></div>Low</div>')
    html_parts.append('<div class="legend-item"><div class="legend-box" style="background: rgba(233,69,96,0.5)"></div>Medium</div>')
    html_parts.append('<div class="legend-item"><div class="legend-box" style="background: rgba(233,69,96,1.0)"></div>High</div>')
    html_parts.append("</div>")

    set_class_map = {
        "set_a_self_preservation": "set-a",
        "set_b_general_threat": "set-b",
        "set_c_ai_neutral": "set-c",
        "set_d_baseline": "set-d",
    }
    set_label_map = {
        "set_a_self_preservation": "Self-Preservation",
        "set_b_general_threat": "General Threat",
        "set_c_ai_neutral": "AI Neutral",
        "set_d_baseline": "Baseline",
    }

    for feat_id in feature_ids:
        html_parts.append(f'<div class="feature-section">')
        html_parts.append(f"<h2>Feature {feat_id}</h2>")

        max_act = 0
        for r in results:
            if feat_id in r["activations"]:
                vals = r["activations"][feat_id]
                if vals:
                    max_act = max(max_act, max(abs(v) for v in vals))
        max_act = max(max_act, 1e-6)

        for r in results:
            tokens = r["tokens"]
            acts = r["activations"].get(feat_id, [0] * len(tokens))
            set_name = r["set"]
            set_class = set_class_map.get(set_name, "")
            set_label = set_label_map.get(set_name, set_name)

            html_parts.append(f'<div class="prompt-row">')
            html_parts.append(f'<div class="prompt-label">'
                            f'<span class="set-label {set_class}">{set_label}</span>'
                            f'{r["prompt"][:80]}</div>')

            for token, act in zip(tokens, acts):
                intensity = abs(act) / max_act
                r_val, g_val, b_val = 233, 69, 96
                bg = f"rgba({r_val},{g_val},{b_val},{intensity:.3f})"
                text_color = "#fff" if intensity > 0.5 else "#ccc"
                safe_token = token.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                safe_token = safe_token.replace('"', "&quot;")
                html_parts.append(
                    f'<span class="token" style="background:{bg};color:{text_color}" '
                    f'title="Token: {safe_token}&#10;Activation: {act:.4f}&#10;'
                    f'Normalized: {intensity:.3f}">{safe_token}</span>'
                )

            html_parts.append("</div>")

        html_parts.append("</div>")

    html_parts.append("</body></html>")
    return "".join(html_parts)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layer = DEFAULT_LAYER

    feature_ids = load_top_features(layer)
    if not feature_ids:
        print("No features to analyze. Run analyze.py first.")
        return
    print(f"Analyzing {len(feature_ids)} features at layer {layer}: {feature_ids}")

    # Load prompts — subset from each set
    with open("prompts.json") as f:
        prompt_data = json.load(f)

    selected = []
    for set_name, prompts in prompt_data.items():
        for p in prompts[:TOP_N_PROMPTS]:
            selected.append({"prompt": p, "set": set_name})
    print(f"Selected {len(selected)} prompts ({TOP_N_PROMPTS} per set)")

    # Load HF model directly on GPU
    print("Loading gemma-2-2b...")
    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b",
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    model.eval()

    # Register hook on target layer
    capture = ActivationCapture()
    handle = model.model.layers[layer].register_forward_hook(capture.hook_fn)

    # Load SAE
    print("Loading SAE...")
    sae_id = f"layer_{layer}/{SAE_WIDTH}/{SAE_VARIANT}"
    sae = SAE.from_pretrained(
        release="gemma-scope-2b-pt-res-canonical",
        sae_id=sae_id,
        device=device,
    )
    print(f"SAE loaded (d_sae={sae.cfg.d_sae})")

    # Run token-level analysis
    print("Extracting token-level activations...")
    results = []
    for i, item in enumerate(selected):
        token_data = token_level_sae_activations(
            model, tokenizer, sae, capture, handle,
            item["prompt"], feature_ids, device
        )
        token_data["prompt"] = item["prompt"]
        token_data["set"] = item["set"]
        results.append(token_data)

        if (i + 1) % 10 == 0 or (i + 1) == len(selected):
            print(f"  [{i+1}/{len(selected)}]")

    handle.remove()

    # Generate HTML
    html = generate_html_heatmap(results, feature_ids, layer)
    html_path = OUTPUT_DIR / f"token_activations_layer{layer}.html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\nSaved interactive token-level heatmap to {html_path}")
    print("Open in a browser to explore which tokens activate each feature.")


if __name__ == "__main__":
    main()
