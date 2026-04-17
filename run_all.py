"""
Master runner — executes the full pipeline in order.

Usage:
    python run_all.py          # Run full pipeline
    python run_all.py --from 3 # Resume from phase 3 (SAE decomposition)

Phases:
    1. extract_activations.py  — Forward pass, cache residual streams
    2. run_sae.py              — SAE encode, extract top-k features
    3. analyze.py              — Statistics + visualizations
    4. interpret.py            — Feature interpretation + findings
    5. token_analysis.py       — Token-level activation maps (bonus)
"""

import subprocess
import sys
import time
from pathlib import Path


PHASES = [
    ("Phase 1: Extract Activations", "extract_activations.py"),
    ("Phase 2: SAE Decomposition", "run_sae.py"),
    ("Phase 3: Analysis & Visualization", "analyze.py"),
    ("Phase 4: Interpretation & Findings", "interpret.py"),
    ("Phase 5: Token-Level Analysis", "token_analysis.py"),
]


def run_phase(name: str, script: str) -> bool:
    """Run a phase script and report success/failure."""
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"  Script: {script}")
    print(f"{'='*60}\n")

    start = time.time()
    result = subprocess.run(
        [sys.executable, script],
        capture_output=False,
    )
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"\nFAILED: {name} (exit code {result.returncode})")
        print(f"  Time: {elapsed:.1f}s")
        return False

    print(f"\nCOMPLETE: {name}")
    print(f"  Time: {elapsed:.1f}s")
    return True


def main():
    # Parse --from argument for resuming
    start_phase = 1
    if "--from" in sys.argv:
        idx = sys.argv.index("--from")
        if idx + 1 < len(sys.argv):
            start_phase = int(sys.argv[idx + 1])

    print("SAE Consciousness Feature Analysis Pipeline")
    print(f"Starting from phase {start_phase}")
    print(f"Total phases: {len(PHASES)}")

    # Verify all scripts exist
    for name, script in PHASES:
        if not Path(script).exists():
            print(f"ERROR: {script} not found!")
            sys.exit(1)

    # Run phases
    total_start = time.time()
    for i, (name, script) in enumerate(PHASES, 1):
        if i < start_phase:
            print(f"SKIP: {name}")
            continue

        success = run_phase(name, script)
        if not success:
            print(f"\nPipeline stopped at {name}.")
            print(f"Fix the issue and resume with: python run_all.py --from {i}")
            sys.exit(1)

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE")
    print(f"  Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f}m)")
    print(f"{'='*60}")
    print(f"\nOutputs:")
    print(f"  data/activations.pkl     — Raw activation vectors")
    print(f"  data/features.csv        — SAE feature decomposition")
    print(f"  output/stats_table.csv   — Statistical analysis")
    print(f"  output/findings.md       — Human-readable findings")
    print(f"  output/interpret_output.txt — Feature interpretation report")
    print(f"  output/*.png             — Visualizations")
    print(f"  output/*.html            — Interactive token heatmaps")


if __name__ == "__main__":
    main()
