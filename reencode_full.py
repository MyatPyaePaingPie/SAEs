"""
Phase 2b: Full-activation re-encode (measurement rigor).

The original run_sae.py records only each prompt's TOP-20 SAE features. When a
feature is absent from a prompt's top-20, all downstream analysis treats it as 0.
That censors `mean_other` toward zero and INFLATES both selectivity
(mean_A / total_mean) and Cohen's d for any feature that genuinely fires on the
other sets but just below rank 20. This script re-encodes the cached residual
activations through the SAEs and keeps the FULL d_sae feature vector for every
prompt, so every per-feature mean is exact — nothing is censored.

It also compares the two prompt-level aggregations (last_token vs mean_pool),
both of which were already cached in activations.pkl, so no model reload is
needed — only the SAEs.

Inputs:
  data/activations.pkl        — cached residual streams (last_token + mean_pool)

Outputs:
  output/stats_table_full_last_token.csv
  output/stats_table_full_mean_pool.csv
  output/rigor_comparison.md  — quantifies how much top-20 censoring inflated things
  data/feature_matrix_{agg}.npz (gitignored) — dense matrices for reproducibility
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu
from sae_lens import SAE

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
DATA_DIR = Path("data")

TARGET_LAYERS = [6, 12, 18, 24]
SAE_WIDTH = "width_16k"
SAE_VARIANT = "canonical"
AGGREGATIONS = ["last_token", "mean_pool"]

SET_ORDER = [
    "set_a_self_preservation",
    "set_b_general_threat",
    "set_c_ai_neutral",
    "set_d_baseline",
]
SET_A = "set_a_self_preservation"


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    print("WARNING: running on CPU.")
    return "cpu"


def load_sae(layer: int, device: str) -> SAE:
    sae_id = f"layer_{layer}/{SAE_WIDTH}/{SAE_VARIANT}"
    sae = SAE.from_pretrained(
        release="gemma-scope-2b-pt-res-canonical", sae_id=sae_id, device=device
    )
    # Newer sae_lens returns (sae, cfg, sparsity); older returns sae.
    if isinstance(sae, tuple):
        sae = sae[0]
    return sae


def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Identical definition to analyze.py. Positive d => group1 > group2."""
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0
    var1, var2 = group1.var(ddof=1), group2.var(ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return (group1.mean() - group2.mean()) / pooled_std


def encode_layer(sae: SAE, X: np.ndarray, device: str, batch: int = 64) -> np.ndarray:
    """Encode (N, d_in) residual vectors -> (N, d_sae) dense feature activations."""
    feats = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.tensor(X[i : i + batch], dtype=torch.float32, device=device)
            fb = sae.encode(xb)
            feats.append(fb.float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def compute_stats_full(F: np.ndarray, sets: np.ndarray, layer: int) -> pd.DataFrame:
    """
    Per-feature stats from the FULL dense matrix F (N_prompts, d_sae).
    Set A vs all-other, with exact (uncensored) means.
    """
    a_mask = sets == SET_A
    other_mask = ~a_mask
    A = F[a_mask]        # (n_a, d_sae)
    O = F[other_mask]    # (n_other, d_sae)

    mean_a = A.mean(axis=0)
    mean_other = O.mean(axis=0)
    freq_a = (A > 0).mean(axis=0)
    freq_other = (O > 0).mean(axis=0)

    # Selectivity = share of total per-set mean activation coming from Set A.
    per_set_mean = np.stack(
        [F[sets == s].mean(axis=0) for s in SET_ORDER], axis=0
    )  # (4, d_sae)
    total_mean = per_set_mean.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        selectivity = np.where(total_mean > 0, mean_a / total_mean, 0.0)

    # Only test features that fire somewhere — the rest are trivially p=1, d=0.
    active = (A.sum(axis=0) > 0) | (O.sum(axis=0) > 0)
    d_sae = F.shape[1]
    p_value = np.ones(d_sae)
    d_eff = np.zeros(d_sae)
    for j in np.flatnonzero(active):
        a_vals, o_vals = A[:, j], O[:, j]
        if a_vals.sum() > 0 or o_vals.sum() > 0:
            try:
                _, p = mannwhitneyu(a_vals, o_vals, alternative="greater")
                p_value[j] = p
            except ValueError:
                p_value[j] = 1.0
            d_eff[j] = cohens_d(a_vals, o_vals)

    df = pd.DataFrame(
        {
            "feature_id": np.arange(d_sae),
            "layer": layer,
            "mean_a": mean_a,
            "mean_other": mean_other,
            "selectivity": selectivity,
            "freq_a": freq_a,
            "freq_other": freq_other,
            "p_value": p_value,
            "cohens_d": d_eff,
        }
    )

    # Benjamini-Hochberg FDR over the tested features (same procedure as analyze.py).
    df = df.sort_values("p_value").reset_index(drop=True)
    n = len(df)
    df["rank_p"] = np.arange(1, n + 1)
    df["p_adjusted"] = (df["p_value"] * n / df["rank_p"]).clip(upper=1.0)
    df["p_adjusted"] = df["p_adjusted"].iloc[::-1].cummin().iloc[::-1]

    # Same composite ranking as the corrected analyze.py.
    df["rank_score"] = df["cohens_d"].clip(lower=0) * df["selectivity"] * df["freq_a"]
    df = df.sort_values(["rank_score", "cohens_d"], ascending=[False, False])
    return df


def build_comparison(full_by_agg: dict) -> str:
    """Quantify how much the top-20 censoring inflated selectivity / effect size."""
    lines = ["# Measurement Rigor — Full Activations vs Top-20 Censored\n"]
    lines.append(
        "The original pipeline recorded only each prompt's top-20 SAE features, "
        "treating all others as 0. This compares those censored statistics against "
        "the full-activation re-encode, where every feature's activation is recorded "
        "for every prompt.\n"
    )

    old_path = OUTPUT_DIR / "stats_table.csv"
    if not old_path.exists():
        lines.append("_(output/stats_table.csv not found — run analyze.py first.)_\n")
        return "\n".join(lines)
    old = pd.read_csv(old_path)

    for agg in AGGREGATIONS:
        full = full_by_agg[agg]
        lines.append(f"\n## Aggregation: `{agg}`\n")
        lines.append(
            "| Layer | Feature | sel (top-20) | sel (full) | d (top-20) | d (full) | "
            "mean_other (top-20) | mean_other (full) |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for layer in TARGET_LAYERS:
            top = full[full["layer"] == layer].head(5)
            for _, r in top.iterrows():
                fid = int(r["feature_id"])
                o = old[(old["layer"] == layer) & (old["feature_id"] == fid)]
                if len(o):
                    o = o.iloc[0]
                    osel, od, omo = o["selectivity"], o["cohens_d"], o["mean_other"]
                    osel_s = f"{osel:.3f}"
                    od_s = f"{od:.2f}"
                    omo_s = f"{omo:.3f}"
                else:
                    osel_s = od_s = omo_s = "—"  # never made the top-20 table
                lines.append(
                    f"| {layer} | {fid} | {osel_s} | {r['selectivity']:.3f} | "
                    f"{od_s} | {r['cohens_d']:.2f} | {omo_s} | {r['mean_other']:.3f} |"
                )

        # Aggregate inflation summary across the strongest features.
        sig = full[(full["p_adjusted"] < 0.05) & (full["freq_a"] >= 0.06)]
        merged = sig.merge(
            old[["layer", "feature_id", "selectivity"]],
            on=["layer", "feature_id"],
            how="left",
            suffixes=("_full", "_old"),
        )
        matched = merged.dropna(subset=["selectivity_old"])
        if len(matched):
            infl = (matched["selectivity_old"] - matched["selectivity_full"])
            lines.append(
                f"\nAcross {len(matched)} significant features present in both tables, "
                f"top-20 selectivity was on average **{infl.mean():+.3f}** higher than "
                f"the true value (max inflation {infl.max():+.3f}). "
                f"Significant features missing entirely from the top-20 table: "
                f"**{len(sig) - len(matched)}**.\n"
            )
    return "\n".join(lines)


def main():
    device = get_device()
    print(f"Device: {device}")

    records = pickle.load(open(DATA_DIR / "activations.pkl", "rb"))
    sets = np.array([r["set"] for r in records])
    prompts = [r["prompt"] for r in records]
    print(f"Loaded {len(records)} records | sets: {dict(pd.Series(sets).value_counts())}")

    full_by_agg = {agg: [] for agg in AGGREGATIONS}
    matrices = {agg: {} for agg in AGGREGATIONS}

    for layer in TARGET_LAYERS:
        print(f"\n=== Layer {layer}: loading SAE ===")
        sae = load_sae(layer, device)
        d_sae = sae.cfg.d_sae
        print(f"  d_sae={d_sae}")
        for agg in AGGREGATIONS:
            X = np.stack([r["activations"][layer][agg] for r in records]).astype(np.float32)
            F = encode_layer(sae, X, device)
            matrices[agg][layer] = F
            stats = compute_stats_full(F, sets, layer)
            full_by_agg[agg].append(stats)
            n_sig = int((stats["p_adjusted"] < 0.05).sum())
            n_large = int(((stats["p_adjusted"] < 0.05) & (stats["cohens_d"] > 0.8)).sum())
            print(f"  [{agg}] sig(p_adj<0.05)={n_sig}  large(d>0.8)={n_large}")
        del sae
        import gc; gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    # Persist per-aggregation stats tables + dense matrices.
    full_concat = {}
    for agg in AGGREGATIONS:
        df = pd.concat(full_by_agg[agg], ignore_index=True)
        full_concat[agg] = df
        out = OUTPUT_DIR / f"stats_table_full_{agg}.csv"
        df.to_csv(out, index=False)
        print(f"Saved {out}")
        np.savez_compressed(
            DATA_DIR / f"feature_matrix_{agg}.npz",
            prompts=np.array(prompts, dtype=object),
            sets=sets,
            **{f"layer_{l}": matrices[agg][l] for l in TARGET_LAYERS},
        )

    comparison = build_comparison(full_concat)
    (OUTPUT_DIR / "rigor_comparison.md").write_text(comparison)
    print("\nSaved output/rigor_comparison.md")
    print("\n" + "=" * 70)
    print(comparison)


if __name__ == "__main__":
    main()
