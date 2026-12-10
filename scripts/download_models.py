"""Download the MediaPipe hand-landmark model (one-time setup).

The model is a free, on-device asset published by Google.  After it is saved to
``models/hand_landmarker.task`` the application runs fully offline.
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MIN_EXPECTED_BYTES = 1_000_000
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = PROJECT_ROOT / "models" / "hand_landmarker.task"


def download_model(target: Path, force: bool = False) -> Path:
    if target.is_file() and target.stat().st_size >= MIN_EXPECTED_BYTES and not force:
        print(f"Model already present: {target} ({target.stat().st_size} bytes)")
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".download")
    print(f"Downloading {MODEL_URL}")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=120) as response:
            with temporary.open("wb") as handle:
                while True:
                    chunk = response.read(64 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        temporary.unlink(missing_ok=True)
        raise SystemExit(f"Download failed: {exc}") from exc

    size = temporary.stat().st_size
    if size < MIN_EXPECTED_BYTES:
        temporary.unlink(missing_ok=True)
        raise SystemExit(f"Downloaded file is unexpectedly small ({size} bytes)")

    temporary.replace(target)
    print(f"Saved {target} ({size} bytes)")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the MediaPipe hand landmark model.")
    parser.add_argument("--force", action="store_true", help="Re-download even if the file exists")
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET, help="Destination path")
    args = parser.parse_args(argv)
    download_model(args.target, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
