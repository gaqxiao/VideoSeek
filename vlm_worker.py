from __future__ import annotations

import json
import sys
from pathlib import Path

from ai_pipeline import VLMClient


def main(request_path: str, output_path: str) -> None:
    payload = json.loads(Path(request_path).read_text(encoding="utf-8"))
    frames = [(float(item["time"]), Path(item["path"])) for item in payload["frames"]]
    result = VLMClient()._request(frames, payload.get("asr_text", ""), payload.get("ocr_text", ""), payload.get("context", {}))
    Path(output_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:3])
