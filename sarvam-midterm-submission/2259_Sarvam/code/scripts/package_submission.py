"""Package the mid-term deliverables into <IITcode>_midterm_submission.zip.

Per Mid-Term Submission Guidelines Section 2:
The ZIP archive must contain exactly:
  report/<IITcode>_midterm_report.pdf
  code/
  dataset/manifest.jsonl
  dataset/hf_link.txt

Usage:
  uv run python scripts/package_submission.py --iit-code IITD --password <password>
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path


def package_submission(iit_code: str, password: str | None = None, output_zip: Path | None = None) -> int:
    """Package midterm report, source code, and dataset into delivery archive."""
    iit_code = iit_code.upper().strip()
    root_dir = Path.cwd()
    output_zip_path = output_zip or root_dir / f"{iit_code}_midterm_submission.zip"

    print(f"=== PACKAGING MID-TERM SUBMISSION: {iit_code} ===")

    # 1. Check report
    report_pdf = root_dir / "report" / f"{iit_code}_midterm_report.pdf"
    if not report_pdf.exists():
        # Check fallback generic name
        generic_pdf = root_dir / "report" / "midterm_report.pdf"
        if generic_pdf.exists():
            report_pdf = generic_pdf
        else:
            print(f"[WARNING] Report PDF not found at {report_pdf} (or report/midterm_report.pdf).", file=sys.stderr)
            print("          Ensure you place your 4-page report PDF in report/ before final upload.", file=sys.stderr)

    # 2. Check manifest.jsonl
    manifest_file = root_dir / "dataset" / "manifest.jsonl"
    if not manifest_file.exists():
        print(f"[ERROR] manifest.jsonl not found at {manifest_file}!", file=sys.stderr)
        print("        Run 'uv run python scripts/export_manifest.py' first.", file=sys.stderr)
        return 1

    # 3. Check hf_link.txt
    hf_link_file = root_dir / "dataset" / "hf_link.txt"
    hf_revision_file = root_dir / "dataset" / "hf_revision.txt"
    if not hf_link_file.exists() and hf_revision_file.exists():
        # Written by scripts/push_to_hf.py after the upload: URL, then commit hash.
        url, rev = (hf_revision_file.read_text(encoding="utf-8").split() + ["", ""])[:2]
        hf_link_file.write_text(f"URL: {url}\nRevision: {rev}\n", encoding="utf-8")
    if not hf_link_file.exists():
        print(f"[WARNING] hf_link.txt not found at {hf_link_file}.", file=sys.stderr)
        print("          Creating a template at dataset/hf_link.txt. Please update with your HF repo URL and commit hash.", file=sys.stderr)
        hf_link_file.parent.mkdir(parents=True, exist_ok=True)
        hf_link_file.write_text(
            "# Private Hugging Face Dataset repository shared with Sarvam\n"
            "URL: https://huggingface.co/datasets/<your-org>/<dataset-repo>\n"
            "Revision: <commit-hash>\n",
            encoding="utf-8",
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        staging_dir = Path(tmp_dir)

        # Structure required by Guidelines:
        # report/<IITcode>_midterm_report.pdf
        # code/
        # dataset/manifest.jsonl
        # dataset/hf_link.txt
        stg_report = staging_dir / "report"
        stg_code = staging_dir / "code"
        stg_dataset = staging_dir / "dataset"

        stg_report.mkdir(parents=True, exist_ok=True)
        stg_code.mkdir(parents=True, exist_ok=True)
        stg_dataset.mkdir(parents=True, exist_ok=True)

        if report_pdf.exists():
            shutil.copyfile(report_pdf, stg_report / f"{iit_code}_midterm_report.pdf")

        shutil.copyfile(manifest_file, stg_dataset / "manifest.jsonl")
        shutil.copyfile(hf_link_file, stg_dataset / "hf_link.txt")

        # Copy the COMMITTED code only (git archive of HEAD): local extras such as
        # the Studio player, launchers, data and secrets can never slip in.
        import io
        import subprocess
        import tarfile
        tar_bytes = subprocess.run(
            ["git", "archive", "--format=tar", "HEAD"], cwd=root_dir, check=True, capture_output=True,
        ).stdout
        with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tf:
            tf.extractall(stg_code, filter="data")

        # Build zip file
        if output_zip_path.exists():
            output_zip_path.unlink()

        if password:
            try:
                import pyzipper
                with pyzipper.AESZipFile(
                    output_zip_path,
                    "w",
                    compression=pyzipper.ZIP_DEFLATED,
                    encryption=pyzipper.WZ_AES,
                ) as zf:
                    zf.setpassword(password.encode("utf-8"))
                    for file_path in staging_dir.rglob("*"):
                        if file_path.is_file():
                            arcname = file_path.relative_to(staging_dir)
                            zf.write(file_path, arcname)
                print("\n[ENCRYPTED] Archive secured with AES-256 password encryption.")
            except ImportError:
                print("[WARNING] pyzipper not installed; falling back to unencrypted zip.", file=sys.stderr)
                import zipfile
                with zipfile.ZipFile(output_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    for file_path in staging_dir.rglob("*"):
                        if file_path.is_file():
                            arcname = file_path.relative_to(staging_dir)
                            zf.write(file_path, arcname)
        else:
            import zipfile
            with zipfile.ZipFile(output_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for file_path in staging_dir.rglob("*"):
                    if file_path.is_file():
                        arcname = file_path.relative_to(staging_dir)
                        zf.write(file_path, arcname)

    print(f"\n[SUCCESS] Packaged submission archive: {output_zip_path} ({output_zip_path.stat().st_size / (1024*1024):.2f} MB)")
    print("\nContents of archive:")
    try:
        import pyzipper
        zf_cls = pyzipper.AESZipFile if password else zipfile.ZipFile
    except ImportError:
        import zipfile
        zf_cls = zipfile.ZipFile

    with zf_cls(output_zip_path, "r") as zf:
        if password and hasattr(zf, "setpassword"):
            zf.setpassword(password.encode("utf-8"))
        for info in zf.infolist()[:15]:
            print(f"  {info.filename} ({info.file_size} bytes)")
        if len(zf.infolist()) > 15:
            print(f"  ... and {len(zf.infolist()) - 15} more files.")

    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iit-code", type=str, default="IITX", help="Your contingent IIT code (e.g. IITB, IITD, IITKGP, IITM)")
    ap.add_argument("--password", type=str, default=None, help="Password for submission ZIP archive")
    ap.add_argument("--output", type=Path, default=None, help="Destination zip path")
    args = ap.parse_args()
    return package_submission(args.iit_code, args.password, args.output)


if __name__ == "__main__":
    sys.exit(main())
