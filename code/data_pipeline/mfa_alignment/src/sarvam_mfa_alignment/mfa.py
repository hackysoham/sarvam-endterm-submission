"""Thin, non-root wrapper around the Montreal Forced Aligner CLI."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


class MfaError(RuntimeError):
    pass


@dataclass(frozen=True)
class MfaRunner:
    env_dir: Path
    root_dir: Path
    work_dir: Path
    jobs: int
    acoustic_model: str = "english_us_arpa"
    g2p_model: str = "english_us_arpa"

    @property
    def mfa_bin(self) -> Path:
        candidate = self.env_dir / "bin" / "mfa"
        if candidate.is_file():
            return candidate
        found = shutil.which("mfa")
        if found:
            return Path(found)
        raise MfaError(
            f"MFA executable not found at {candidate}. Run bash ./setup.sh install "
            "on the login node first."
        )

    @property
    def ffmpeg_bin(self) -> Path:
        candidate = self.env_dir / "bin" / "ffmpeg"
        if candidate.is_file():
            return candidate
        found = shutil.which("ffmpeg")
        if found:
            return Path(found)
        raise MfaError("ffmpeg was not found in the MFA environment or PATH.")

    def _run(
        self,
        args: Sequence[str],
        *,
        check: bool = True,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        if os.geteuid() == 0:
            raise MfaError(
                "Run this package as the cluster user, not root. MFA's database "
                "server refuses root; no user creation or sudo is required."
            )
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["MFA_ROOT_DIR"] = str(self.root_dir)
        env["PATH"] = str(self.env_dir / "bin") + os.pathsep + env.get("PATH", "")
        command = [str(self.mfa_bin), *map(str, args)]
        print("+", " ".join(command), flush=True)
        return subprocess.run(
            command,
            env=env,
            check=check,
            text=True,
            capture_output=capture_output,
        )

    def version(self) -> str:
        result = self._run(["version"], capture_output=True)
        return (result.stdout or result.stderr).strip()

    def download_models(self) -> None:
        self._run(["model", "download", "acoustic", self.acoustic_model])
        self._run(["model", "download", "g2p", self.g2p_model])

    def make_dictionary(self, wordlist: Path, dictionary: Path, *, clean: bool = True) -> None:
        args = [
            "g2p",
            str(wordlist),
            self.g2p_model,
            str(dictionary),
            "-j",
            str(self.jobs),
        ]
        if clean:
            args.append("--clean")
        self._run(args)

    def align(
        self,
        corpus: Path,
        dictionary: Path,
        output: Path,
        *,
        beam: int,
        retry_beam: int,
        clean: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        args = [
            "align",
            str(corpus),
            str(dictionary),
            self.acoustic_model,
            str(output),
            "-j",
            str(self.jobs),
            "--single_speaker",
            "--output_format",
            "json",
            "--beam",
            str(beam),
            "--retry_beam",
            str(retry_beam),
        ]
        if clean:
            args.append("--clean")
        return self._run(args, check=False)
