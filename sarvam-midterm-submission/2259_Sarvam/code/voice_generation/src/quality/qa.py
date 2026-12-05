"""QA listening-sample sheet generator and statistical error-rate bound tally."""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any



def clopper_pearson_upper_bound(k: int, n: int, confidence: float = 0.95) -> float:
    """Compute Clopper-Pearson 95% exact one-sided binomial upper bound on error rate."""
    from scipy.stats import beta  # lazy: scipy.stats adds ~1 s to every CLI start-up

    if n <= 0:
        return 1.0
    if k == 0:
        return float(1.0 - (1.0 - confidence) ** (1.0 / n))
    return float(beta.ppf(confidence, k + 1, n - k))


def create_qa_sample(
    manifest_path: str | Path,
    out_dir: str | Path = "outputs/qa",
    sample_size: int = 60,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Sample >= 60 random kept clips into an HTML listening sheet and audit CSV."""
    manifest_path = Path(manifest_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    records: list[dict[str, Any]] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    if not records:
        raise ValueError("Cannot sample QA: manifest is empty")

    n = min(len(records), max(sample_size, 60))
    rng = random.Random(seed)
    sampled = rng.sample(records, n)

    # Write CSV
    csv_path = out_dir / "qa_sample.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "audio", "text", "verdict", "notes"])
        writer.writeheader()
        for r in sampled:
            hi_text = ""
            if r.get("sentences"):
                hi_text = " ".join(s.get("hi_text", "") for s in r["sentences"])
            writer.writerow({
                "id": r.get("id"),
                "audio": r.get("audio"),
                "text": hi_text,
                "verdict": "",  # To be filled during audit: pass or fail
                "notes": "",
            })

    # Generate HTML Listening Sheet
    html_path = out_dir / "qa_sample.html"
    rows_html = []
    for idx, r in enumerate(sampled, 1):
        rid = r.get("id")
        audio_rel = r.get("audio", "")
        # Link relative to manifest parent
        audio_src = f"../{audio_rel}"
        hi_text = ""
        if r.get("sentences"):
            hi_text = " ".join(s.get("hi_text", "") for s in r["sentences"])
        dur = r.get("duration", 0.0)

        rows_html.append(f"""
        <tr>
            <td>{idx}</td>
            <td><code>{rid}</code></td>
            <td><strong>{dur:.2f}s</strong></td>
            <td>{hi_text}</td>
            <td><audio controls preload="none" src="{audio_src}"></audio></td>
            <td>
                <select id="v_{rid}">
                    <option value="pending">Pending</option>
                    <option value="pass">Pass</option>
                    <option value="fail">Fail (Error)</option>
                </select>
            </td>
        </tr>""")

    html_content = f"""<!DOCTYPE html>
<html lang="hi">
<head>
    <meta charset="UTF-8">
    <title>Mr. Meeseks - QA Listening Audit Sheet</title>
    <style>
        body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #fafafa; color: #1f2937; }}
        h1 {{ margin-bottom: 8px; }}
        p {{ color: #4b5563; margin-top: 0; }}
        table {{ width: 100%; border-collapse: collapse; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #e5e7eb; }}
        th {{ background: #f3f4f6; font-weight: 600; }}
        audio {{ height: 32px; width: 220px; }}
        code {{ background: #f3f4f6; padding: 2px 6px; border-radius: 4px; }}
    </style>
</head>
<body>
    <h1>Mr. Meeseks - QA Listening Sheet</h1>
    <p>Sample size: {n} clips | Calibrated error-rate bound: 0 errors in 60 clips proves &lt; 4.9% error rate.</p>
    <table>
        <thead>
            <tr>
                <th>#</th>
                <th>ID</th>
                <th>Duration</th>
                <th>Hindi Transcript</th>
                <th>Audio Playback</th>
                <th>Audit Verdict</th>
            </tr>
        </thead>
        <tbody>
            {"".join(rows_html)}
        </tbody>
    </table>
</body>
</html>"""
    html_path.write_text(html_content, encoding="utf-8")
    print(f"Generated QA sample ({n} clips) at {csv_path} and {html_path}")
    return csv_path, html_path


def tally_error_rate_bound(csv_path: str | Path) -> dict[str, Any]:
    """Tally QA verdicts from audit CSV and calculate Clopper-Pearson error-rate bound."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Audit CSV not found: {csv_path}")

    total = 0
    passed = 0
    failed = 0
    pending = 0

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            verdict = str(row.get("verdict", "")).strip().lower()
            if verdict in ("pass", "ok", "good"):
                passed += 1
            elif verdict in ("fail", "bad", "error"):
                failed += 1
            else:
                pending += 1

    audited = passed + failed
    bound = clopper_pearson_upper_bound(failed, audited) if audited > 0 else 1.0

    result = {
        "total_sample": total,
        "audited": audited,
        "passed": passed,
        "failed": failed,
        "pending": pending,
        "upper_bound_95": round(bound, 4),
        "upper_bound_pct": round(bound * 100, 2),
    }

    print("\n--- QA Listening Audit Tally ---")
    print(f"Total Sampled : {total}")
    print(f"Audited       : {audited} (Passed: {passed}, Failed: {failed}, Pending: {pending})")
    if audited > 0:
        print(f"95% Error Bound: < {result['upper_bound_pct']}% error rate")
        if failed == 0 and audited >= 60:
            print("Verified: Statistical guarantee < 4.9% error rate met.")
    print("--------------------------------\n")
    return result
