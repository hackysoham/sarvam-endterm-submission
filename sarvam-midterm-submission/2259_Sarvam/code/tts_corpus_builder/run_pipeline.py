"""
run_pipeline.py
───────────────
Master runner: executes all 5 pipeline steps in sequence.
Usage:
    python run_pipeline.py                    # run all steps
    python run_pipeline.py --steps 1 2 3     # run specific steps
    python run_pipeline.py --domain finance  # run for one domain only
"""

import argparse
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

STEPS = {
    1: ("Download Transcripts",   "scripts.step1_download"),
    2: ("Clean & Punctuate",      "scripts.step2_clean"),
    3: ("Pack Clips",             "scripts.step3_pack"),
    4: ("Audit Entities",         "scripts.step4_audit"),
    5: ("Export Final Corpus",    "scripts.step5_export"),
}

def run_step(step_num: int, domain: str | None = None):
    label, module_path = STEPS[step_num]
    print(f"\n{'-'*60}")
    print(f"  Step {step_num}: {label}")
    print(f"{'-'*60}")
    t0 = time.time()
    import importlib
    mod = importlib.import_module(module_path)
    mod.run(domain=domain)
    elapsed = time.time() - t0
    print(f"  [OK] Done in {elapsed:.1f}s")

def main():
    parser = argparse.ArgumentParser(description="TTS Corpus Builder Pipeline")
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 2, 3, 4, 5],
                        help="Which steps to run (1-5). Default: all")
    parser.add_argument("--domain", type=str, default=None,
                        help="Run for a single domain only (e.g. --domain finance)")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  TTS CORPUS BUILDER")
    print("="*60)

    for step_num in sorted(args.steps):
        if step_num not in STEPS:
            print(f"  [X] Unknown step: {step_num}. Valid steps: 1-5")
            sys.exit(1)
        run_step(step_num, domain=args.domain)

    print("\n" + "="*60)
    print("  [DONE] Pipeline complete! Check output/ for results.")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
