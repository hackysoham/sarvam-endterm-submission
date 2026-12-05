"""
app.py
──────
Interactive Web UI for TTS Corpus Builder.
Allows users to:
  1. Input and manage YouTube playlist URLs per domain.
  2. Run the pipeline with real-time logs and progress tracking.
  3. Preview generated clips with Channel, Title, URL, Word count, Duration, and Keys.
  4. Download output/sentences.jsonl (Mr-Meeseks ready), manifest.jsonl, or all files in a zip.

Run locally:
    python app.py
Open:
    http://127.0.0.1:5000
"""

import os
import sys
import json
import time
import zipfile
import threading
from io import BytesIO
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file, Response

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).parent
PLAYLISTS_DIR = ROOT / "playlists"
TRANSCRIPTS_DIR = ROOT / "transcripts"
OUTPUT_DIR = ROOT / "output"
GAZETTEERS_DIR = ROOT / "gazetteers"

app = Flask(__name__, template_folder="templates", static_folder="static")

# Pipeline execution state
state_lock = threading.Lock()
pipeline_state = {
    "running": False,
    "current_step": 0,
    "step_name": "",
    "logs": [],
    "error": None,
    "started_at": 0,
    "finished_at": 0,
}


class LogStream:
    """Redirects stdout to buffer for real-time frontend streaming."""
    def __init__(self, original_stdout):
        self.original = original_stdout

    def write(self, s):
        self.original.write(s)
        if s.strip():
            with state_lock:
                # Keep last 500 lines
                pipeline_state["logs"].append(s.strip())
                if len(pipeline_state["logs"]) > 500:
                    pipeline_state["logs"] = pipeline_state["logs"][-500:]

    def flush(self):
        self.original.flush()


def run_pipeline_task(steps: list[int], domain: str | None = None):
    """Executes pipeline steps in background thread."""
    global pipeline_state
    from scripts import step1_download, step2_clean, step3_pack, step4_audit, step5_export

    step_map = {
        1: ("Download Transcripts", step1_download.run),
        2: ("Clean & Punctuate", step2_clean.run),
        3: ("Pack 10–60s Clips", step3_pack.run),
        4: ("Audit Named Entities", step4_audit.run),
        5: ("Export Mr-Meeseks Corpus", step5_export.run),
    }

    old_stdout = sys.stdout
    sys.stdout = LogStream(old_stdout)

    try:
        with state_lock:
            pipeline_state["running"] = True
            pipeline_state["error"] = None
            pipeline_state["logs"] = [f"🚀 Pipeline started at {time.strftime('%H:%M:%S')}"]
            pipeline_state["started_at"] = time.time()

        for s in steps:
            if s not in step_map:
                continue
            name, func = step_map[s]
            with state_lock:
                pipeline_state["current_step"] = s
                pipeline_state["step_name"] = name
            print(f"\n{'='*50}\n▶ Step {s}: {name}\n{'='*50}")
            func(domain=domain)

        with state_lock:
            pipeline_state["logs"].append(f"✅ Pipeline completed successfully at {time.strftime('%H:%M:%S')}!")
            pipeline_state["finished_at"] = time.time()

    except Exception as e:
        with state_lock:
            pipeline_state["error"] = str(e)
            pipeline_state["logs"].append(f"❌ Error: {e}")
    finally:
        sys.stdout = old_stdout
        with state_lock:
            pipeline_state["running"] = False
            pipeline_state["current_step"] = 0
            pipeline_state["step_name"] = ""


# ─── API Routes ──────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/domains", methods=["GET", "POST"])
def manage_domains():
    PLAYLISTS_DIR.mkdir(parents=True, exist_ok=True)

    if request.method == "POST":
        data = request.json or {}
        domain = data.get("domain", "").strip().lower()
        urls_text = data.get("urls", "").strip()

        if not domain:
            return jsonify({"error": "Domain name is required"}), 400

        # Sanitize domain name
        domain = "".join(c for c in domain if c.isalnum() or c in ("_", "-"))
        pfile = PLAYLISTS_DIR / f"{domain}.txt"

        lines = [u.strip() for u in urls_text.splitlines() if u.strip()]
        content = f"# {domain.capitalize()} Domain Playlists\n" + "\n".join(lines) + "\n"
        pfile.write_text(content, encoding="utf-8")

        return jsonify({"message": f"Saved {len(lines)} playlist URLs for '{domain}'", "domain": domain})

    # GET: return all domains and their URLs
    result = []
    for f in sorted(PLAYLISTS_DIR.glob("*.txt")):
        dom = f.stem
        raw_lines = [line.strip() for line in f.read_text(encoding="utf-8").splitlines()]
        urls = [l for l in raw_lines if l and not l.startswith("#")]
        result.append({
            "domain": dom,
            "url_count": len(urls),
            "urls": urls,
            "file": f.name
        })

    return jsonify({"domains": result})


@app.route("/api/domains/<domain>", methods=["DELETE"])
def delete_domain(domain):
    pfile = PLAYLISTS_DIR / f"{domain}.txt"
    if pfile.exists():
        pfile.unlink()
        return jsonify({"message": f"Deleted domain '{domain}'"})
    return jsonify({"error": "Domain not found"}), 404


@app.route("/api/run", methods=["POST"])
def start_pipeline():
    with state_lock:
        if pipeline_state["running"]:
            return jsonify({"error": "Pipeline is already running"}), 400

    data = request.json or {}
    steps = data.get("steps", [1, 2, 3, 4, 5])
    domain = data.get("domain") or None

    t = threading.Thread(target=run_pipeline_task, args=(steps, domain), daemon=True)
    t.start()

    return jsonify({"message": "Pipeline started in background", "steps": steps, "domain": domain})


@app.route("/api/status", methods=["GET"])
def get_status():
    with state_lock:
        return jsonify(pipeline_state)


@app.route("/api/results", methods=["GET"])
def get_results():
    sentences_file = OUTPUT_DIR / "sentences.jsonl"
    if not sentences_file.exists():
        # Fallback to final_corpus or packed_clips
        sentences_file = OUTPUT_DIR / "final_corpus.jsonl"
    if not sentences_file.exists():
        sentences_file = OUTPUT_DIR / "packed_clips.jsonl"

    if not sentences_file.exists():
        return jsonify({"exists": False, "message": "No output files generated yet. Run the pipeline first."})

    records = []
    with open(sentences_file, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if line.strip():
                records.append(json.loads(line))

    # Calculate statistics
    total_clips = len(records)
    total_words = sum(r.get("word_count", 0) for r in records)
    total_sec = sum(r.get("est_duration_sec", 0.0) for r in records)
    total_hours = round(total_sec / 3600.0, 2)
    avg_duration = round(total_sec / max(total_clips, 1), 1)

    # Bin distribution
    bins = {"10-20s": 0, "20-40s": 0, "40-60s": 0}
    domain_counts = {}
    for r in records:
        sec = r.get("est_duration_sec", 0.0)
        if sec < 20:
            bins["10-20s"] += 1
        elif sec < 40:
            bins["20-40s"] += 1
        else:
            bins["40-60s"] += 1

        dom = r.get("category", r.get("domain", "unknown"))
        domain_counts[dom] = domain_counts.get(dom, 0) + 1

    # Optional search / filter query
    q = request.args.get("q", "").strip().lower()
    dom_filter = request.args.get("domain", "").strip()

    filtered = records
    if dom_filter:
        filtered = [r for r in filtered if r.get("category") == dom_filter or r.get("domain") == dom_filter]
    if q:
        filtered = [r for r in filtered if q in r.get("text", "").lower() or q in r.get("title", "").lower() or q in r.get("channel", "").lower()]

    limit = int(request.args.get("limit", 50))
    offset = int(request.args.get("offset", 0))

    return jsonify({
        "exists": True,
        "stats": {
            "total_clips": total_clips,
            "total_words": total_words,
            "total_hours": total_hours,
            "avg_duration_sec": avg_duration,
            "duration_bins": bins,
            "domain_breakdown": domain_counts,
        },
        "total_filtered": len(filtered),
        "items": filtered[offset : offset + limit]
    })


@app.route("/api/download/<filename>")
def download_file(filename):
    if filename == "all_corpus.zip":
        # Create ZIP in memory containing all output files
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
            for f in OUTPUT_DIR.glob("*.*"):
                zip_file.write(f, arcname=f.name)
        buffer.seek(0)
        return send_file(buffer, as_attachment=True, download_name="tts_corpus_all.zip", mimetype="application/zip")

    target = OUTPUT_DIR / filename
    if target.exists():
        return send_file(target, as_attachment=True, download_name=filename)
    return jsonify({"error": f"File '{filename}' not found. Run pipeline step 5 first."}), 404


if __name__ == "__main__":
    PLAYLISTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 60)
    print("  [TTS] TTS Corpus Builder Web Interface")
    print("  [URL] Open in your browser: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    app.run(host="127.0.0.1", port=5000, debug=False)
