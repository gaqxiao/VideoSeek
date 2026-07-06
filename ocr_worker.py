from __future__ import annotations

import json
import os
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
    threshold = max(0.0, min(1.0, float(os.getenv("OCR_CONFIDENCE_THRESHOLD", "0.70"))))
    for index, frame in enumerate(frames):
        result, _ = engine(frame)
        lines = []
        confidences = []
        seen = set()
        for item in result or []:
            if len(item) >= 3 and float(item[2]) >= threshold:
                text = str(item[1]).strip()
                normalized_line = re.sub(r"\s+", " ", text).lower()
                if text and normalized_line not in seen:
                    lines.append(text)
                    confidences.append(float(item[2]))
                    seen.add(normalized_line)
        text = " ".join(lines)
        normalized = re.sub(r"\W+", "", text).lower()
        similarity = SequenceMatcher(None, normalized, previous).ratio() if normalized and previous else 0
        if normalized and similarity < 0.82:
            observations.append({"time": round(index * seconds, 3), "text": text, "confidence": round(sum(confidences) / len(confidences), 4), "frame": Path(frame).name})
            previous = normalized
    Path(output_path).write_text(json.dumps(observations, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:4])
