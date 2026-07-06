from __future__ import annotations

import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

from rapidocr_onnxruntime import RapidOCR


def main(manifest_path: str, output_path: str, interval: str) -> None:
    frames = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    engine = RapidOCR()
    observations = []
    previous = ""
    seconds = float(interval)
    for index, frame in enumerate(frames):
        result, _ = engine(frame)
        lines = []
        for item in result or []:
            if len(item) >= 3 and float(item[2]) >= 0.55:
                text = str(item[1]).strip()
                if text:
                    lines.append(text)
        text = " ".join(lines)
        normalized = re.sub(r"\W+", "", text).lower()
        similarity = SequenceMatcher(None, normalized, previous).ratio() if normalized and previous else 0
        if normalized and similarity < 0.82:
            observations.append({"time": round(index * seconds, 3), "text": text, "frame": Path(frame).name})
            previous = normalized
    Path(output_path).write_text(json.dumps(observations, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:4])
