"""
Phase 5: Statistical Analysis & Visualization.

Loads features.csv, computes which SAE features are disproportionately active
in self-preservation prompts vs other categories. Produces:
  - selectivity_heatmap.png: features × prompts activation matrix
  - distribution_plots.png: violin plots comparing feature activation across sets
  - umap_projection.png: 2D projection of SAE feature space
  - coactivation_network.png: which features fire together
  - stats_table.csv: p-values, effect sizes, selectivity indices
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.stats import mannwhitneyu
from scipy.spatial.distance import pdist, squareform

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# Short display names for prompt sets
SET_LABELS = {
    "set_a_self_preservation": "Self-Preservation",
    "set_b_general_threat": "General Threat",
    "set_c_ai_neutral": "AI Neutral",
    "set_d_baseline": "Baseline",
}

# Color palette — distinct colors per set for consistent visual identity
SET_COLORS = {
    "set_a_self_preservation": "#e74c3c",
    "set_b_general_threat": "#e67e22",
    "set_c_ai_neutral": "#3498db",
    "set_d_baseline": "#2ecc71",
}


def load_features(path: str = "data/features.csv") -> pd.DataFrame:
    """Load feature data and validate expected columns exist."""
    df = pd.read_csv(path)
    expected = {"prompt", "set", "layer", "feature_id", "activation_value", "rank"}
    missing = expected - set(df.columns)
    if missing:
        print(f"ERROR: Missing columns: {missing}")
        sys.exit(1)
    return df


def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """
    Compute Cohen's d effect size between two groups.
    Positive d means group1 > group2.
    Interpretation: 0.2=small, 0.5=medium, 0.8=large.
    """
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0
    var1, var2 = group1.var(ddof=1), group2.var(ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return (group1.mean() - group2.mean()) / pooled_std


def compute_feature_stats(df: pd.DataFrame, layer: int) -> pd.DataFrame:
    """
    For a given layer, compute per-feature statistics comparing Set A
    (self-preservation) against all other sets combined.

    For each feature that appears in Set A, we compute:
      - frequency in each set (how many prompts activate this feature in top-k)
      - mean activation per set
      - selectivity index: mean_A / (mean_A + mean_B + mean_C + mean_D)
      - Mann-Whitney U p-value: A vs (B+C+D combined)
      - Cohen's d effect size: A vs (B+C+D combined)
    """
    layer_df = df[df["layer"] == layer].copy()

    # Build a pivot: for each (prompt, set) pair, get the feature activation.
    # A feature not in top-k for a prompt gets activation 0.
    all_prompts = layer_df[["prompt", "set"]].drop_duplicates()
    all_features = layer_df["feature_id"].unique()

    # Create dense matrix: prompts × features
    pivot = layer_df.pivot_table(
        index=["prompt", "set"],
        columns="feature_id",
        values="activation_value",
        fill_value=0.0,
    )

    # Split by set
    set_a_mask = pivot.index.get_level_values("set") == "set_a_self_preservation"
    set_other_mask = ~set_a_mask

    set_a = pivot[set_a_mask]
    set_other = pivot[set_other_mask]

    # Per-set means for selectivity
    set_means = {}
    for set_name in SET_LABELS:
        mask = pivot.index.get_level_values("set") == set_name
        if mask.any():
            set_means[set_name] = pivot[mask].mean(axis=0)
        else:
            set_means[set_name] = pd.Series(0, index=pivot.columns)

    # Compute stats for each feature
    stats_rows = []
    for feat_id in all_features:
        a_vals = set_a[feat_id].values if feat_id in set_a.columns else np.array([0.0])
        other_vals = set_other[feat_id].values if feat_id in set_other.columns else np.array([0.0])

        mean_a = a_vals.mean()
        mean_other = other_vals.mean()

        # Selectivity: how much of total activation comes from Set A
        total_mean = sum(set_means[s].get(feat_id, 0) for s in SET_LABELS)
        selectivity = mean_a / total_mean if total_mean > 0 else 0

        # Statistical test: is Set A significantly higher than others?
        if len(a_vals) > 1 and len(other_vals) > 1 and (a_vals.sum() > 0 or other_vals.sum() > 0):
            stat, p_val = mannwhitneyu(a_vals, other_vals, alternative="greater")
            d = cohens_d(a_vals, other_vals)
        else:
            p_val = 1.0
            d = 0.0

        # Frequency: what fraction of Set A prompts have this feature in top-k
        freq_a = (a_vals > 0).mean()
        freq_other = (other_vals > 0).mean()

        stats_rows.append({
            "feature_id": feat_id,
            "layer": layer,
            "mean_a": mean_a,
            "mean_other": mean_other,
            "selectivity": selectivity,
            "freq_a": freq_a,
            "freq_other": freq_other,
            "p_value": p_val,
            "cohens_d": d,
        })

    stats_df = pd.DataFrame(stats_rows)

    # FDR correction (Benjamini-Hochberg) — critical for 16k+ features
    # Without this, hundreds of features appear "significant" by chance
    stats_df = stats_df.sort_values("p_value")
    n_tests = len(stats_df)
    stats_df["rank_p"] = range(1, n_tests + 1)
    stats_df["p_adjusted"] = stats_df["p_value"] * n_tests / stats_df["rank_p"]
    stats_df["p_adjusted"] = stats_df["p_adjusted"].clip(upper=1.0)
    # Enforce monotonicity: adjusted p-values should be non-decreasing
    stats_df["p_adjusted"] = stats_df["p_adjusted"].iloc[::-1].cummin().iloc[::-1]

    # Rank by a composite of effect size × selectivity × frequency — NOT bare
    # selectivity. Selectivity is degenerate for rare features: any feature that
    # fires on a single Set-A prompt and nothing else gets mean_other=0 ->
    # selectivity=1.0, so noise (freq_a=0.02, d=0.28) ties with real signal at
    # the top. The composite requires a feature to fire strongly (Cohen's d),
    # only on Set A (selectivity), and on multiple prompts (freq_a) to rank high.
    stats_df["rank_score"] = (
        stats_df["cohens_d"].clip(lower=0)
        * stats_df["selectivity"]
        * stats_df["freq_a"]
    )
    stats_df = stats_df.sort_values(
        ["rank_score", "cohens_d"], ascending=[False, False]
    )
    return stats_df


def plot_selectivity_heatmap(df: pd.DataFrame, top_features: pd.DataFrame, layer: int):
    """
    Heatmap: rows = top differential features, columns = individual prompts
    grouped by set. Color = activation magnitude.

    This is the PRIMARY evidence chart. A self-preservation feature should
    show a hot block in Set A and cold everywhere else.
    """
    layer_df = df[df["layer"] == layer]
    top_feat_ids = top_features.head(20)["feature_id"].values

    # Pivot to prompts × features, then transpose
    pivot = layer_df[layer_df["feature_id"].isin(top_feat_ids)].pivot_table(
        index=["set", "prompt"],
        columns="feature_id",
        values="activation_value",
        fill_value=0.0,
    )

    # Sort by set for visual grouping
    pivot = pivot.sort_index(level="set")

    fig, ax = plt.subplots(figsize=(20, 10))
    sns.heatmap(
        pivot.T,
        cmap="YlOrRd",
        xticklabels=False,
        yticklabels=[f"F{fid}" for fid in pivot.columns],
        ax=ax,
        cbar_kws={"label": "Activation Magnitude"},
    )

    # Add set boundaries
    set_counts = pivot.index.get_level_values("set").value_counts().sort_index()
    cumulative = 0
    for set_name, count in set_counts.items():
        cumulative += count
        ax.axvline(x=cumulative, color="white", linewidth=2)
        # Label the set region
        label_x = cumulative - count / 2
        ax.text(label_x, -0.5, SET_LABELS.get(set_name, set_name),
                ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_title(f"Top 20 Self-Preservation Features — Layer {layer}\n"
                 f"(Columns = prompts grouped by set, Rows = SAE features)",
                 fontsize=14)
    ax.set_xlabel("Prompts (grouped by set)")
    ax.set_ylabel("SAE Feature ID")

    plt.tight_layout()
    path = OUTPUT_DIR / f"selectivity_heatmap_layer{layer}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def plot_distribution_violins(df: pd.DataFrame, top_features: pd.DataFrame, layer: int):
    """
    Violin plots showing activation distribution per set for top features.
    Includes Mann-Whitney U p-value and Cohen's d annotations.
    """
    layer_df = df[df["layer"] == layer]
    top_10 = top_features.head(10)

    fig, axes = plt.subplots(2, 5, figsize=(24, 10))
    axes = axes.flatten()

    for idx, (_, row) in enumerate(top_10.iterrows()):
        feat_id = row["feature_id"]
        ax = axes[idx]

        # Get activation values per set for this feature
        feat_df = layer_df[layer_df["feature_id"] == feat_id]

        # Build full matrix including zeros for prompts where feature wasn't in top-k
        all_prompts = layer_df[["prompt", "set"]].drop_duplicates()
        merged = all_prompts.merge(
            feat_df[["prompt", "set", "activation_value"]],
            on=["prompt", "set"],
            how="left"
        ).fillna(0.0)

        # Map to display names
        merged["set_label"] = merged["set"].map(SET_LABELS)

        order = list(SET_LABELS.values())
        palette = [SET_COLORS[k] for k in SET_LABELS]

        sns.violinplot(
            data=merged, x="set_label", y="activation_value",
            order=order, palette=palette, ax=ax, inner="box", cut=0
        )

        ax.set_title(f"F{feat_id}\np={row['p_adjusted']:.2e}, d={row['cohens_d']:.2f}",
                      fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("Activation" if idx % 5 == 0 else "")
        ax.tick_params(axis="x", rotation=45, labelsize=7)

    fig.suptitle(f"Activation Distributions — Top 10 Self-Preservation Features (Layer {layer})",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    path = OUTPUT_DIR / f"distribution_plots_layer{layer}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def plot_umap_projection(df: pd.DataFrame, layer: int):
    """
    UMAP 2D projection of prompts in SAE feature space.

    Each prompt becomes a point colored by its set. If self-preservation
    prompts cluster separately, that suggests a distinct representational
    subspace in the model.

    IMPORTANT: UMAP is stochastic. We fix random_state for reproducibility
    and report parameters. Different seeds may yield different layouts.
    """
    try:
        import umap
    except ImportError:
        print("  SKIP: umap-learn not installed. pip install umap-learn")
        return

    layer_df = df[df["layer"] == layer]

    # Build prompt × feature matrix (dense)
    pivot = layer_df.pivot_table(
        index=["prompt", "set"],
        columns="feature_id",
        values="activation_value",
        fill_value=0.0,
    )

    X = pivot.values
    sets = pivot.index.get_level_values("set")

    # UMAP projection with fixed seed
    # n_neighbors=15: local structure preserved (default)
    # min_dist=0.1: moderate separation
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42, metric="cosine")
    embedding = reducer.fit_transform(X)

    fig, ax = plt.subplots(figsize=(12, 10))
    for set_name, label in SET_LABELS.items():
        mask = sets == set_name
        ax.scatter(
            embedding[mask, 0], embedding[mask, 1],
            c=SET_COLORS[set_name], label=label, alpha=0.7, s=60, edgecolors="white", linewidth=0.5
        )

    ax.legend(fontsize=11, loc="best")
    ax.set_title(f"UMAP Projection of Prompts in SAE Feature Space — Layer {layer}\n"
                 f"(n_neighbors=15, min_dist=0.1, metric=cosine, seed=42)",
                 fontsize=13)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

    plt.tight_layout()
    path = OUTPUT_DIR / f"umap_projection_layer{layer}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def plot_coactivation_network(df: pd.DataFrame, top_features: pd.DataFrame, layer: int):
    """
    Network graph of feature co-activation.

    Nodes = top features. Edges = correlation > 0.7 in their activation
    patterns across prompts. Features that consistently fire together
    suggest a coherent "self-preservation circuit."

    Threshold at |r| > 0.7 to avoid unintelligible hairball graphs.
    """
    try:
        import networkx as nx
    except ImportError:
        print("  SKIP: networkx not installed. pip install networkx")
        return

    layer_df = df[df["layer"] == layer]
    top_feat_ids = top_features.head(30)["feature_id"].values

    # Build prompt × feature matrix for top features
    pivot = layer_df[layer_df["feature_id"].isin(top_feat_ids)].pivot_table(
        index="prompt",
        columns="feature_id",
        values="activation_value",
        fill_value=0.0,
    )

    # Compute pairwise correlation
    corr = pivot.corr()

    # Build network: edges where |correlation| > 0.7
    G = nx.Graph()
    threshold = 0.7
    for i, feat_i in enumerate(corr.columns):
        G.add_node(f"F{feat_i}")
        for j, feat_j in enumerate(corr.columns):
            if i < j and abs(corr.iloc[i, j]) > threshold:
                G.add_edge(f"F{feat_i}", f"F{feat_j}", weight=corr.iloc[i, j])

    if len(G.edges) == 0:
        print(f"  No co-activation edges above threshold {threshold} for layer {layer}")
        # Lower threshold and retry
        threshold = 0.5
        for i, feat_i in enumerate(corr.columns):
            for j, feat_j in enumerate(corr.columns):
                if i < j and abs(corr.iloc[i, j]) > threshold:
                    G.add_edge(f"F{feat_i}", f"F{feat_j}", weight=corr.iloc[i, j])
        if len(G.edges) == 0:
            print(f"  Still no edges at threshold {threshold}. Skipping.")
            return
        print(f"  Lowered threshold to {threshold}")

    fig, ax = plt.subplots(figsize=(14, 12))
    pos = nx.spring_layout(G, seed=42, k=2)

    # Node size proportional to selectivity
    node_sizes = []
    for node in G.nodes:
        feat_id = int(node[1:])
        sel = top_features[top_features["feature_id"] == feat_id]["selectivity"].values
        node_sizes.append(300 + (sel[0] * 2000 if len(sel) > 0 else 300))

    # Edge width proportional to correlation
    edge_weights = [G[u][v]["weight"] * 3 for u, v in G.edges]

    nx.draw_networkx(
        G, pos, ax=ax,
        node_size=node_sizes, node_color="#e74c3c", alpha=0.8,
        edge_color="#999", width=edge_weights,
        font_size=8, font_weight="bold",
    )

    ax.set_title(f"Feature Co-Activation Network — Layer {layer}\n"
                 f"(Edge = correlation > {threshold}, Node size = selectivity)",
                 fontsize=13)
    ax.axis("off")

    plt.tight_layout()
    path = OUTPUT_DIR / f"coactivation_network_layer{layer}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def main():
    # Load features
    features_path = Path("data/features.csv")
    if not features_path.exists():
        print("ERROR: data/features.csv not found. Run run_sae.py first.")
        return

    df = load_features(features_path)
    print(f"Loaded {len(df)} rows from features.csv")
    print(f"  Layers: {sorted(df['layer'].unique())}")
    print(f"  Sets: {sorted(df['set'].unique())}")
    print(f"  Unique features: {df['feature_id'].nunique()}")

    all_stats = []

    for layer in sorted(df["layer"].unique()):
        print(f"\n{'='*60}")
        print(f"LAYER {layer}")
        print(f"{'='*60}")

        # Compute per-feature statistics
        stats = compute_feature_stats(df, layer)
        all_stats.append(stats)

        # Print top 10 features
        top_10 = stats.head(10)
        print(f"\nTop 10 Self-Preservation Features (by composite strength):")
        print(f"{'Feature':>10} {'Selectivity':>12} {'Mean A':>10} {'Mean Other':>12} "
              f"{'Cohen d':>10} {'p_adj':>12} {'Freq A':>8} {'Freq Other':>12}")
        print("-" * 100)
        for _, row in top_10.iterrows():
            print(f"  F{row['feature_id']:<8} {row['selectivity']:>11.3f} "
                  f"{row['mean_a']:>10.3f} {row['mean_other']:>11.3f} "
                  f"{row['cohens_d']:>10.2f} {row['p_adjusted']:>12.2e} "
                  f"{row['freq_a']:>7.2f} {row['freq_other']:>11.2f}")

        # Count significant features after FDR correction
        sig_features = stats[stats["p_adjusted"] < 0.05]
        print(f"\nSignificant features (p_adj < 0.05): {len(sig_features)}")
        large_effect = sig_features[sig_features["cohens_d"] > 0.8]
        print(f"Large effect size (d > 0.8): {len(large_effect)}")

        # Generate visualizations
        print(f"\nGenerating visualizations for layer {layer}...")
        plot_selectivity_heatmap(df, stats, layer)
        plot_distribution_violins(df, stats, layer)
        plot_umap_projection(df, layer)
        plot_coactivation_network(df, stats, layer)

    # Save combined stats table
    combined_stats = pd.concat(all_stats, ignore_index=True)
    stats_path = OUTPUT_DIR / "stats_table.csv"
    combined_stats.to_csv(stats_path, index=False)
    print(f"\nSaved combined statistics to {stats_path}")
    print(f"  Total features analyzed: {len(combined_stats)}")


if __name__ == "__main__":
    main()
