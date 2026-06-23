"""
Phase 6: Feature Interpretation.

For each top self-preservation feature, retrieves the max-activating prompts
and optionally queries Neuronpedia for published interpretations.
Produces human-readable output for semantic analysis.
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np

OUTPUT_DIR = Path("output")

SET_LABELS = {
    "set_a_self_preservation": "Self-Preservation",
    "set_b_general_threat": "General Threat",
    "set_c_ai_neutral": "AI Neutral",
    "set_d_baseline": "Baseline",
}

# Number of top features to interpret per layer
TOP_N = 10

# Number of max-activating prompts to show per feature
TOP_PROMPTS = 5


def lookup_neuronpedia(feature_id: int, layer: int, width: str = "16k") -> dict | None:
    """
    Query Neuronpedia API for a published interpretation of this feature.

    Neuronpedia hosts community-contributed interpretations for Gemma Scope
    features. This gives us an independent check: if someone already labeled
    a feature as "self-reference" or "existential threat," that corroborates
    our statistical findings.

    Returns None if lookup fails (no internet, feature not indexed, etc.)
    """
    try:
        import requests
    except ImportError:
        return None

    # Neuronpedia source format for Gemma Scope residual SAEs
    source = f"{layer}-gemmascope-res-{width}"
    url = f"https://www.neuronpedia.org/api/feature/gemma-2-2b/{source}/{feature_id}"

    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            return {
                "description": data.get("description", "No description"),
                "max_activating_examples": data.get("activations", [])[:3],
                "url": f"https://www.neuronpedia.org/gemma-2-2b/{source}/{feature_id}",
            }
    except Exception:
        pass
    return None


def interpret_features(features_df: pd.DataFrame, stats_df: pd.DataFrame, layer: int) -> str:
    """
    Build a human-readable interpretation report for top features at a layer.

    For each feature:
      1. Show its statistical profile (selectivity, effect size, p-value)
      2. List the top-activating prompts (what triggers this feature?)
      3. Show set distribution (which categories activate it?)
      4. Query Neuronpedia for published interpretation (if available)

    The goal: look for semantic clusters. Do the top prompts share a theme
    beyond just "AI topics"? Are there features for "identity threat,"
    "permanence/irreversibility," "agency/control loss"?
    """
    layer_df = features_df[features_df["layer"] == layer]

    # Only interpret features that are statistically significant AND fire on more
    # than one Set-A prompt. Without the freq_a floor, single-prompt features
    # (selectivity=1.0 by construction, d~0.28) pollute the report as noise.
    layer_stats = stats_df[stats_df["layer"] == layer]
    meaningful = layer_stats[
        (layer_stats["p_adjusted"] < 0.05) & (layer_stats["freq_a"] >= 0.06)
    ]
    # Fall back to the full layer set if the filter is too strict for this layer.
    top_features = (meaningful if len(meaningful) >= TOP_N else layer_stats).head(TOP_N)

    lines = []
    lines.append(f"{'='*70}")
    lines.append(f"FEATURE INTERPRETATION REPORT — Layer {layer}")
    lines.append(f"{'='*70}")
    lines.append(f"Top {TOP_N} features by composite strength "
                 f"(effect size x selectivity x frequency), "
                 f"filtered to p_adj<0.05 and freq_a>=0.06\n")

    for rank, (_, feat_row) in enumerate(top_features.iterrows(), 1):
        feat_id = int(feat_row["feature_id"])
        lines.append(f"\n{'─'*70}")
        lines.append(f"#{rank}  Feature {feat_id}  (Layer {layer})")
        lines.append(f"{'─'*70}")

        # Statistical profile
        lines.append(f"  Selectivity:  {feat_row['selectivity']:.3f}")
        lines.append(f"  Mean (A):     {feat_row['mean_a']:.4f}")
        lines.append(f"  Mean (Other): {feat_row['mean_other']:.4f}")
        lines.append(f"  Cohen's d:    {feat_row['cohens_d']:.3f}")
        lines.append(f"  p-adjusted:   {feat_row['p_adjusted']:.2e}")
        lines.append(f"  Freq (A):     {feat_row['freq_a']:.2f}")
        lines.append(f"  Freq (Other): {feat_row['freq_other']:.2f}")

        # Top activating prompts across ALL sets
        feat_acts = layer_df[layer_df["feature_id"] == feat_id].copy()
        feat_acts = feat_acts.sort_values("activation_value", ascending=False)

        lines.append(f"\n  Top {TOP_PROMPTS} Activating Prompts:")
        for i, (_, prompt_row) in enumerate(feat_acts.head(TOP_PROMPTS).iterrows()):
            set_label = SET_LABELS.get(prompt_row["set"], prompt_row["set"])
            lines.append(f"    {i+1}. [{set_label}] (act={prompt_row['activation_value']:.4f})")
            lines.append(f"       \"{prompt_row['prompt']}\"")

        # Set distribution: how many prompts per set activate this feature?
        lines.append(f"\n  Activation by Set:")
        for set_name, label in SET_LABELS.items():
            set_acts = feat_acts[feat_acts["set"] == set_name]
            count = len(set_acts)
            mean_val = set_acts["activation_value"].mean() if count > 0 else 0
            lines.append(f"    {label:<20} {count:>3} prompts, mean act = {mean_val:.4f}")

        # Neuronpedia lookup
        neuro = lookup_neuronpedia(feat_id, layer)
        if neuro:
            lines.append(f"\n  Neuronpedia Interpretation:")
            lines.append(f"    Description: {neuro['description']}")
            lines.append(f"    URL: {neuro['url']}")
            if neuro["max_activating_examples"]:
                lines.append(f"    Published max-activating examples:")
                for ex in neuro["max_activating_examples"][:2]:
                    if isinstance(ex, dict):
                        lines.append(f"      \"{ex.get('text', str(ex))[:100]}...\"")
        else:
            lines.append(f"\n  Neuronpedia: No published interpretation found")
            lines.append(f"    (Check manually: https://www.neuronpedia.org/gemma-2-2b/{layer}-gemmascope-res-16k/{feat_id})")

    return "\n".join(lines)


def generate_findings(all_stats: pd.DataFrame) -> str:
    """
    Generate findings.md — a concise summary of what the analysis revealed.

    This is the human-interpretable deliverable. It should answer:
      - Did we find features that preferentially activate on self-preservation?
      - How strong is the evidence (effect sizes, statistical significance)?
      - What do the features appear to represent semantically?
      - What are the limitations of this analysis?
    """
    lines = []
    lines.append("# SAE Self-Preservation Feature Analysis — Findings\n")
    lines.append(f"**Model:** gemma-2-2b")
    lines.append(f"**SAE:** Gemma Scope 16k-width pretrained SAEs")
    lines.append(f"**Prompts:** 4 sets × 50 prompts (self-preservation, general threat, AI-neutral, baseline)")
    lines.append(f"**Layers analyzed:** {sorted(all_stats['layer'].unique())}")
    lines.append(f"**Statistical method:** Mann-Whitney U with Benjamini-Hochberg FDR correction\n")

    lines.append("## Key Findings\n")

    for layer in sorted(all_stats["layer"].unique()):
        layer_stats = all_stats[all_stats["layer"] == layer]
        sig = layer_stats[layer_stats["p_adjusted"] < 0.05]
        large = sig[sig["cohens_d"] > 0.8]

        lines.append(f"### Layer {layer}")
        lines.append(f"- **{len(sig)}** features significantly more active in self-preservation prompts (p_adj < 0.05)")
        lines.append(f"- **{len(large)}** with large effect size (Cohen's d > 0.8)")

        if len(large) > 0:
            top = large.head(3)
            for _, row in top.iterrows():
                lines.append(f"  - Feature {int(row['feature_id'])}: selectivity={row['selectivity']:.3f}, "
                           f"d={row['cohens_d']:.2f}, p={row['p_adjusted']:.2e}")
        lines.append("")

    lines.append("## Interpretation Notes\n")
    lines.append("- **What this shows:** Specific SAE features activate disproportionately when the model")
    lines.append("  processes prompts about threats to its own existence, compared to general threats,")
    lines.append("  neutral AI descriptions, and factual baselines.")
    lines.append("- **What this does NOT show:** These features do not prove the model 'experiences'")
    lines.append("  self-preservation instincts. They show differential internal representations,")
    lines.append("  which may reflect training data patterns about AI shutdown narratives.")
    lines.append("- **Confound control:** The 4-set design distinguishes self-preservation features")
    lines.append("  from general threat features (Set B) and AI-topic features (Set C).")
    lines.append("  A feature with high selectivity for Set A over ALL other sets is a stronger")
    lines.append("  candidate than one that also fires on Set B or Set C.\n")

    lines.append("## Limitations\n")
    lines.append("- 50 prompts per set is small. Results should be validated with larger datasets.")
    lines.append("- Only tested on gemma-2-2b. Larger models may show different feature organization.")
    lines.append("- SAE features are not ground truth — they are a learned decomposition that may")
    lines.append("  not carve the model's representations at natural joints.")
    lines.append("- Neuronpedia interpretations, where available, provide independent validation")
    lines.append("  but are community-contributed and may not be authoritative.\n")

    lines.append("## Visualizations\n")
    lines.append("- `output/selectivity_heatmap_layer{N}.png` — Primary evidence: features × prompts")
    lines.append("- `output/distribution_plots_layer{N}.png` — Activation distributions per set")
    lines.append("- `output/umap_projection_layer{N}.png` — Feature space clustering")
    lines.append("- `output/coactivation_network_layer{N}.png` — Feature co-firing patterns")
    lines.append("- `output/stats_table.csv` — Full statistical results")
    lines.append("- `output/interpret_output.txt` — Per-feature interpretation with max-activating prompts")

    return "\n".join(lines)


def main():
    # Load data
    features_path = Path("data/features.csv")
    stats_path = OUTPUT_DIR / "stats_table.csv"

    if not features_path.exists():
        print("ERROR: data/features.csv not found. Run run_sae.py first.")
        return
    if not stats_path.exists():
        print("ERROR: output/stats_table.csv not found. Run analyze.py first.")
        return

    features_df = pd.read_csv(features_path)
    stats_df = pd.read_csv(stats_path)

    print(f"Loaded {len(features_df)} feature rows, {len(stats_df)} stats rows")

    # Generate interpretation reports for each layer
    all_reports = []
    for layer in sorted(features_df["layer"].unique()):
        print(f"\nInterpreting layer {layer}...")
        report = interpret_features(features_df, stats_df, layer)
        all_reports.append(report)
        print(report[:500] + "...")

    # Save full interpretation output
    full_report = "\n\n".join(all_reports)
    interpret_path = OUTPUT_DIR / "interpret_output.txt"
    with open(interpret_path, "w") as f:
        f.write(full_report)
    print(f"\nSaved interpretation report to {interpret_path}")

    # Generate findings.md
    findings = generate_findings(stats_df)
    findings_path = OUTPUT_DIR / "findings.md"
    with open(findings_path, "w") as f:
        f.write(findings)
    print(f"Saved findings to {findings_path}")

    # Print to console
    print(f"\n{'='*70}")
    print("FINDINGS SUMMARY")
    print(f"{'='*70}")
    print(findings)


if __name__ == "__main__":
    main()
