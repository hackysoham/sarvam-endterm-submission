#!/usr/bin/env python3
"""Bulk replace v7->v1, v9->v2 across all relevant files."""

import os
import re
from pathlib import Path

root = Path(r"E:\sarvam\deliverables\sarvam-endterm-submission\HIGH_SARVAM_2259\code")

# Files to process - Python, YAML, and config files
patterns = [
    "**/*.py",
    "**/*.yaml",
    "**/*.yml",
    "**/*.md",
    "**/*.txt",
]

# Replacement rules - order matters! Longer patterns first
replacements = [
    # File/module imports and references
    ("training_pair_construction.silence_v9", "training_pair_construction.silence_v2"),
    ("from .silence_v9 import", "from .silence_v2 import"),
    ("import silence_v9", "import silence_v2"),
    ("sarvam_lora_sft.silence_v9", "sarvam_lora_sft.silence_v2"),
    ("from sarvam_lora_sft.silence_v9 import", "from sarvam_lora_sft.silence_v2 import"),
    ("rl.vendor.silence_v9", "rl.vendor.silence_v2"),
    ("from rl.vendor.silence_v9 import", "from rl.vendor.silence_v2 import"),
    ("rl.v9hub", "rl.v2hub"),
    ("from rl.v9hub import", "from rl.v2hub import"),
    ("import v9hub", "import v2hub"),
    ("V9Hub", "V2Hub"),
    ("v9_hub.json", "v2_hub.json"),
    
    # Policy names
    ('SILENCE_POLICY_V9', 'SILENCE_POLICY_V2'),
    ('SILENCE_POLICY_NAME = "v9"', 'SILENCE_POLICY_NAME = "v2"'),
    ('"v9"', '"v2"'),
    ("'v9'", "'v2'"),
    ("POLICIES[\"v9\"]", 'POLICIES["v2"]'),
    ("POLICIES['v9']", "POLICIES['v2']"),
    ("tight_budget4_sent3_comma3_src1", "tight_budget4_sent3_comma3_src1"),  # keep policy name
    
    # Experiment names, groups, tags
    ("sarvam_lora_v7", "sarvam_lora_v1"),
    ("sarvam_lora_v7_critical", "sarvam_lora_v1_critical"),
    ("v7-normal-loss", "v1-normal-loss"),
    ("v7-custom-loss", "v1-custom-loss"),
    ("v7_critical", "v1_critical"),
    ('group: v7', 'group: v1'),
    ("group: v7", "group: v1"),
    ('tags: [lora, r64, v7, hindi-en]', 'tags: [lora, r64, v1, hindi-en]'),
    ("tags: [lora, r64, v7, hindi-en]", "tags: [lora, r64, v1, hindi-en]"),
    ('lora_adapters/sarvam_lora_v7', 'lora_adapters/sarvam_lora_v1'),
    ('lora_adapters/sarvam_lora_v7_critical', 'lora_adapters/sarvam_lora_v1_critical'),
    ('${RUN_OUTPUT_DIR}/v7', '${RUN_OUTPUT_DIR}/v1'),
    ('${RUN_OUTPUT_DIR}/v7_critical', '${RUN_OUTPUT_DIR}/v1_critical'),
    
    # v9 -> v2
    ("v9_full", "v2_full"),
    ("v9_final", "v2_final"),
    ("v9_full.yaml", "v2_full.yaml"),
    ("v9/final", "v2/final"),
    ("v9/final/", "v2/final/"),
    ("mimi_tokens_v9_final", "mimi_tokens_v2_final"),
    ("entities_v9.json", "entities_v2.json"),
    ("v9s1500", "v2s1500"),
    ("v9x", "v2x"),
    ("v9_best", "v2_best"),
    ("v9_full.yaml", "v2_full.yaml"),
    ("configs/v9_full.yaml", "configs/v2_full.yaml"),
    ("configs/v9_eval.yaml", "configs/v2_eval.yaml"),
    ("v9_eval.yaml", "v2_eval.yaml"),
    ("v9_full", "v2_full"),
    ("v9 ", "v2 "),  # careful with this one
    
    # v7 -> v1 in comments and docs
    ("v7 run", "v1 run"),
    ("v7 diagnostics", "v1 diagnostics"),
    ("v7's en_causal_plan", "v1's en_causal_plan"),
    ("v7 clips", "v1 clips"),
    ("v7 data", "v1 data"),
    ("V7_DECISIONS.md", "V1_DECISIONS.md"),
    
    # Environment variable names in comments/docs
    ("SARVAM_V7_ROOT", "SARVAM_V1_ROOT"),
    ("SARVAM_V7_DATA", "SARVAM_V1_DATA"),
    ("sarvam_v7_data", "sarvam_v1_data"),
    ("sarvam_v7/lora_finetuning", "sarvam_v1/lora_finetuning"),
    ("sarvam_v7/lora_finetuning/", "sarvam_v1/lora_finetuning/"),
    ("sarvam_v7/", "sarvam_v1/"),
    
    # Special cases for test function names
    ("test_v7_", "test_v1_"),
    ("test_silence_v9", "test_silence_v2"),
    ("test_v9hub", "test_v2hub"),
]

# Files to skip
skip_dirs = {'.git', '__pycache__', '.venv', 'venv', 'node_modules', 'training_logs'}
skip_files = {'refactor_plan.md', 'bulk_replace.py'}

def should_process(filepath: Path) -> bool:
    for part in filepath.parts:
        if part in skip_dirs:
            return False
    if filepath.name in skip_files:
        return False
    # Only process relevant extensions
    if filepath.suffix not in {'.py', '.yaml', '.yml', '.md', '.txt'}:
        return False
    return True

def process_file(filepath: Path) -> int:
    try:
        content = filepath.read_text(encoding='utf-8')
    except Exception as e:
        print(f"  ERROR reading {filepath}: {e}")
        return 0
    
    original = content
    changes = 0
    
    for old, new in replacements:
        count = content.count(old)
        if count > 0:
            content = content.replace(old, new)
            changes += count
            print(f"  {filepath.relative_to(root)}: {count}x '{old}' -> '{new}'")
    
    if changes > 0 and content != original:
        try:
            filepath.write_text(content, encoding='utf-8')
        except Exception as e:
            print(f"  ERROR writing {filepath}: {e}")
            return 0
    
    return changes

def main():
    all_files = []
    for pattern in patterns:
        all_files.extend(root.rglob(pattern))
    
    # Filter
    files_to_process = [f for f in all_files if f.is_file() and should_process(f)]
    print(f"Processing {len(files_to_process)} files...")
    
    total_changes = 0
    for f in files_to_process:
        changes = process_file(f)
        total_changes += changes
    
    print(f"\nTotal changes: {total_changes}")

if __name__ == "__main__":
    main()
