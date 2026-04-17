"""
Phase 4: SAE Feature Decomposition.

Loads pretrained Gemma Scope SAEs and encodes the extracted activations
through them. For each prompt × layer, records the top active features
by magnitude. Outputs features.csv for statistical analysis.
"""

import pickle
from pathlib import Path

import torch
import numpy as np
import pandas as pd

from sae_lens import SAE


# Match the layers from extract_activations.py
TARGET_LAYERS = [6, 12, 18, 24]

# SAE width — 16k features for exploration.
SAE_WIDTH = "width_16k"

# Variant — 'canonical' is the available variant for gemma-scope-2b-pt-res-canonical
SAE_VARIANT = "canonical"

# How many top features to record per prompt
TOP_K = 20

# Aggregation method for prompt-level activation.
# "last_token" uses only the final token's representation.
# "mean_pool" averages across all token positions.
AGGREGATION = "last_token"


def get_device():
    """Pick the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    else:
        print("WARNING: Running SAE encoding on CPU.")
        return "cpu"


def load_sae_for_layer(layer: int, device: str) -> SAE:
    """
    Load a pretrained Gemma Scope SAE for a specific layer.

    The SAE ID format is: layer_{N}/width_{W}/{variant}
    Release name: gemma-scope-2b-pt-res-canonical

    IMPORTANT: Avoid 'canonical' variant (mostly deleted from HF).
    Use 'average_l0_XX' variants which are reliably available.
    """
    sae_id = f"layer_{layer}/{SAE_WIDTH}/{SAE_VARIANT}"
    print(f"  Loading SAE: {sae_id}")

    sae = SAE.from_pretrained(
        release="gemma-scope-2b-pt-res-canonical",
        sae_id=sae_id,
        device=device,
    )
    return sae


def encode_activations(sae: SAE, activations: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Pass an activation vector through the SAE encoder.

    The SAE encodes the (d_model=2304) residual stream vector into a
    sparse (d_sae=16384) feature vector. Most entries are zero; the
    nonzero entries indicate which learned features are active.

    Returns:
        top_indices: (TOP_K,) feature IDs sorted by activation magnitude
        top_values: (TOP_K,) corresponding activation values
    """
    # Convert to tensor: shape (1, d_model)
    act_tensor = torch.tensor(activations, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        # SAE encode: (1, d_model) -> (1, d_sae)
        feature_acts = sae.encode(act_tensor)

    # Get top-k features by activation magnitude
    feature_acts_squeezed = feature_acts.squeeze(0)  # (d_sae,)
    top_k = torch.topk(feature_acts_squeezed, k=TOP_K)

    top_indices = top_k.indices.cpu().numpy()
    top_values = top_k.values.cpu().numpy()

    return top_indices, top_values


def main():
    device = get_device()
    print(f"Device: {device}")

    # Load activations from Phase 3
    activations_path = Path("data/activations.pkl")
    if not activations_path.exists():
        print("ERROR: data/activations.pkl not found. Run extract_activations.py first.")
        return

    with open(activations_path, "rb") as f:
        records = pickle.load(f)
    print(f"Loaded {len(records)} activation records")

    # Process one layer at a time to save memory
    rows = []
    total = len(records)

    for layer in TARGET_LAYERS:
        print(f"\n  Loading SAE for layer {layer}...")
        sae = load_sae_for_layer(layer, device)
        print(f"  SAE loaded (d_sae={sae.cfg.d_sae})")

        for i, record in enumerate(records):
            prompt = record["prompt"]
            set_name = record["set"]

            act_vector = record["activations"][layer][AGGREGATION]
            top_indices, top_values = encode_activations(sae, act_vector, device)

            for rank, (feat_id, feat_val) in enumerate(zip(top_indices, top_values)):
                rows.append({
                    "prompt": prompt,
                    "set": set_name,
                    "layer": layer,
                    "feature_id": int(feat_id),
                    "activation_value": float(feat_val),
                    "rank": rank + 1,
                })

            if (i + 1) % 50 == 0 or (i + 1) == total:
                print(f"    [{i+1}/{total}] {prompt[:50]}...")

        # Free SAE before loading next one
        del sae
        import gc; gc.collect()
        torch.cuda.empty_cache()

    # Save to CSV
    df = pd.DataFrame(rows)
    output_path = Path("data/features.csv")
    df.to_csv(output_path, index=False)

    print(f"\nSaved {len(df)} rows to {output_path}")
    print(f"  {len(records)} prompts × {len(TARGET_LAYERS)} layers × {TOP_K} features = {len(df)} rows")
    print(f"  Unique features: {df['feature_id'].nunique()}")
    print(f"  Aggregation: {AGGREGATION}")


if __name__ == "__main__":
    main()
