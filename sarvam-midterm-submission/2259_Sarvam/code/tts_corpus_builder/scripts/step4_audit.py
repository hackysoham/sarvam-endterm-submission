"""
scripts/step4_audit.py
──────────────────────
Step 4: Runs a named entity coverage audit against gazetteer files.

For each category (brands, places, names), counts how many times
each entity appears in the packed corpus and flags:
  - Missing entities (0 occurrences)
  - Low-frequency entities (< configured threshold)

Writes: output/audit_report.json
        output/missing_entities.txt  (easy to pipe into sourcing searches)
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from utils.config_loader import load_config

ROOT = Path(__file__).parent.parent
OUTPUT_DIR = ROOT / "output"
GAZETTEERS_DIR = ROOT / "gazetteers"
PACKED_CLIPS_PATH = OUTPUT_DIR / "packed_clips.jsonl"


def load_gazetteer(file_path: Path) -> list[str]:
    """Load entity list from a plain text file (one entity per line, # for comments)."""
    if not file_path.exists():
        return []
    return [
        line.strip() for line in file_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def run(domain: str | None = None):
    cfg = load_config()
    min_occ: int = cfg.get("entity_min_occurrences", 3)
    low_freq: int = cfg.get("low_freq_threshold", 3)

    if not PACKED_CLIPS_PATH.exists():
        print("  [X] packed_clips.jsonl not found. Run step 3 first.")
        return

    # Load corpus
    records: list[dict] = []
    with open(PACKED_CLIPS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if domain is None or r["domain"] == domain:
                    records.append(r)

    all_text = " ".join(r["text"] for r in records)
    print(f"\n  Auditing {len(records)} clips ({len(all_text)} chars)")

    # Load gazetteers
    gazetteer_files = sorted(GAZETTEERS_DIR.glob("*.txt"))
    if not gazetteer_files:
        print("  [X] No gazetteer files found in gazetteers/. Add brands.txt, places.txt, names.txt")
        return

    report: dict = {
        "total_clips": len(records),
        "total_chars": len(all_text),
        "categories": {}
    }
    all_missing: list[str] = []

    for gaz_file in gazetteer_files:
        category = gaz_file.stem
        entities = load_gazetteer(gaz_file)
        if not entities:
            continue

        counts: dict[str, int] = {}
        for entity in entities:
            counts[entity] = all_text.count(entity)

        missing = [e for e, c in counts.items() if c == 0]
        low = [e for e, c in counts.items() if 1 <= c < low_freq]
        good = [e for e, c in counts.items() if c >= low_freq]

        coverage_pct = round(len(good) / max(len(entities), 1) * 100, 1)

        report["categories"][category] = {
            "total_entities_in_gazetteer": len(entities),
            "coverage_percent": coverage_pct,
            "good_coverage": len(good),
            "low_frequency": len(low),
            "missing": len(missing),
            "missing_list": sorted(missing),
            "low_freq_list": sorted(low),
        }
        all_missing.extend(missing)

        print(f"\n  ── {category.upper()}")
        print(f"     Total in gazetteer : {len(entities)}")
        print(f"     Coverage (≥{min_occ}x)  : {coverage_pct}%  ({len(good)} entities)")
        print(f"     Low frequency (<{low_freq}x): {len(low)} entities")
        print(f"     Missing (0x)       : {len(missing)} entities")
        if missing[:5]:
            print(f"     Sample missing     : {', '.join(missing[:5])}")

    # Per-domain clip distribution summary
    domain_stats: dict[str, dict] = defaultdict(lambda: {"clips": 0, "est_hours": 0.0})
    for r in records:
        domain_stats[r["domain"]]["clips"] += 1
        domain_stats[r["domain"]]["est_hours"] += r["est_duration_sec"] / 3600

    report["domain_distribution"] = {
        dom: {"clips": v["clips"], "est_hours": round(v["est_hours"], 2)}
        for dom, v in domain_stats.items()
    }

    print("\n  ── DOMAIN DISTRIBUTION")
    for dom, v in sorted(domain_stats.items()):
        print(f"     {dom:<20} {v['clips']:>5} clips   {v['est_hours']:.2f} hrs")

    # Save reports
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / "audit_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    missing_path = OUTPUT_DIR / "missing_entities.txt"
    missing_path.write_text("\n".join(sorted(set(all_missing))), encoding="utf-8")

    print(f"\n  -- Audit report saved -> {report_path}")
    print(f"     Missing entities list -> {missing_path}")
    print(f"     Use missing_entities.txt to find targeted YouTube searches.")


if __name__ == "__main__":
    run()
