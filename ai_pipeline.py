from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
from collections import Counter
from pathlib import Path
from typing import Callable

import jieba
import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi


Progress = Callable[[str, int, str | None], None]


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _tokens(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.lower()).strip()
    words = [word.strip() for word in jieba.cut(text) if word.strip()]
    chars = [text[i:i + 2] for i in range(max(0, len(text) - 1)) if not text[i:i + 2].isspace()]
    return words + chars


def _safe_json(content: str) -> dict:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I)
    return json.loads(content)


class DeepSeekClient:
    def __init__(self) -> None:
        key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("DEEPSEEK_V3_API_KEY")
        self.enabled = bool(key)
        self.model = os.getenv("DEEPSEEK_MODEL", "deepseek-v3-0324")
        self.base_url = os.getenv("DEEPSEEK_BASE_URL", "https://tokenhub.tencentmaas.com/v1")
        self.client = OpenAI(api_key=key, base_url=self.base_url, timeout=120) if key else None

    def json(self, system: str, user: str) -> dict:
        if not self.client:
            raise RuntimeError("未设置 DEEPSEEK_API_KEY 或 DEEPSEEK_V3_API_KEY")
        kwargs = dict(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.1,
            max_tokens=4096,
        )
        try:
            response = self.client.chat.completions.create(**kwargs, response_format={"type": "json_object"})
        except Exception:
            response = self.client.chat.completions.create(**kwargs)
        return _safe_json(response.choices[0].message.content or "{}")


class RealVideoAnalyzer:
    _model = None
    _ocr = None
    _model_lock = threading.Lock()

    def __init__(self, analysis_root: Path):
        self.analysis_root = analysis_root
        self.whisper_model = os.getenv("WHISPER_MODEL", "small")
        self.frame_interval = max(2.0, float(os.getenv("OCR_FRAME_INTERVAL", "5")))
        self.deepseek = DeepSeekClient()

    def _whisper(self):
        with self._model_lock:
            if self.__class__._model is None:
                from faster_whisper import WhisperModel
                self.__class__._model = WhisperModel(self.whisper_model, device="cpu", compute_type="int8")
        return self.__class__._model

    def _rapidocr(self):
        with self._model_lock:
            if self.__class__._ocr is None:
                from rapidocr_onnxruntime import RapidOCR
                self.__class__._ocr = RapidOCR()
        return self.__class__._ocr

    def _extract_audio(self, video: Path, target: Path) -> None:
        cmd = ["ffmpeg", "-y", "-i", str(video), "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(target)]
        subprocess.run(cmd, check=True, capture_output=True, timeout=3600)

    def _transcribe(self, audio: Path) -> tuple[str, list[dict]]:
        segments, info = self._whisper().transcribe(
            str(audio), beam_size=5, vad_filter=True,
            initial_prompt="请输出带有正确标点的中文句子。技术术语和英文名称保留原文。",
        )
        result = [{"start": round(float(s.start), 3), "end": round(float(s.end), 3), "text": s.text.strip()} for s in segments if s.text.strip()]
        return info.language, result

    def _extract_frames(self, video: Path, folder: Path) -> list[Path]:
        folder.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-y", "-i", str(video), "-vf", f"fps=1/{self.frame_interval},scale=960:-2", "-q:v", "4", str(folder / "%08d.jpg")]
        subprocess.run(cmd, check=True, capture_output=True, timeout=3600)
        return sorted(folder.glob("*.jpg"))

    def _run_ocr(self, frames: list[Path], progress: Progress) -> list[dict]:
        engine = self._rapidocr()
        observations: list[dict] = []
        previous = ""
        for index, frame in enumerate(frames):
            result, _ = engine(str(frame))
            lines = []
            for item in result or []:
                if len(item) >= 3 and float(item[2]) >= 0.55:
                    text = str(item[1]).strip()
                    if text:
                        lines.append(text)
            text = " ".join(lines)
            normalized = re.sub(r"\W+", "", text).lower()
            if normalized and normalized != previous:
                observations.append({"time": round(index * self.frame_interval, 3), "text": text, "frame": frame.name})
                previous = normalized
            if index % 10 == 0:
                progress("ocr", 55 + int(20 * (index + 1) / max(1, len(frames))), f"OCR {index + 1}/{len(frames)}")
        return observations

    @staticmethod
    def _make_chunks(asr: list[dict], ocr: list[dict], duration: float) -> list[dict]:
        chunks: list[dict] = []
        current: list[dict] = []
        for segment in asr:
            current.append(segment)
            span = current[-1]["end"] - current[0]["start"]
            if span >= 28 or len(current) >= 8:
                chunks.append(RealVideoAnalyzer._chunk(len(chunks), current, ocr))
                current = []
        if current:
            chunks.append(RealVideoAnalyzer._chunk(len(chunks), current, ocr))
        if not chunks:
            # Silent videos remain searchable through OCR.
            for index, item in enumerate(ocr):
                end = ocr[index + 1]["time"] if index + 1 < len(ocr) else min(duration, item["time"] + 10)
                chunks.append({"id": f"chunk-{index + 1}", "start": item["time"], "end": end, "asr_text": "", "ocr_text": item["text"], "text": item["text"]})
        return chunks

    @staticmethod
    def _chunk(index: int, parts: list[dict], ocr: list[dict]) -> dict:
        start, end = parts[0]["start"], parts[-1]["end"]
        ocr_text = " ".join(item["text"] for item in ocr if start - 2 <= item["time"] <= end + 2)
        asr_text = " ".join(item["text"] for item in parts)
        return {"id": f"chunk-{index + 1}", "start": start, "end": end, "asr_text": asr_text, "ocr_text": ocr_text, "text": f"{asr_text} {ocr_text}".strip()}

    def _enrich(self, title: str, chunks: list[dict]) -> list[dict]:
        if not self.deepseek.enabled:
            for chunk in chunks:
                chunk.update(title=chunk["asr_text"][:24] or chunk["ocr_text"][:24] or "视频片段", summary=(chunk["asr_text"] or chunk["ocr_text"])[:100], tags=[])
            return chunks
        system = "你是视频内容分析器。根据真实ASR和OCR文本生成片段标题、摘要和标签。不得虚构。只输出JSON对象。"
        for offset in range(0, len(chunks), 15):
            batch = chunks[offset:offset + 15]
            payload = [{"id": c["id"], "start": c["start"], "end": c["end"], "asr": c["asr_text"], "ocr": c["ocr_text"]} for c in batch]
            user = f"视频标题：{title}\n请返回 {{\"segments\":[{{\"id\":...,\"title\":...,\"summary\":...,\"tags\":[...]}}]}}\n数据：{json.dumps(payload, ensure_ascii=False)}"
            try:
                enriched = {item["id"]: item for item in self.deepseek.json(system, user).get("segments", [])}
            except Exception:
                enriched = {}
            for chunk in batch:
                item = enriched.get(chunk["id"], {})
                chunk.update(
                    title=item.get("title") or (chunk["asr_text"] or chunk["ocr_text"] or "视频片段")[:24],
                    summary=item.get("summary") or (chunk["asr_text"] or chunk["ocr_text"])[:100],
                    tags=item.get("tags") or [],
                )
        return chunks

    @staticmethod
    def _analysis(title: str, language: str, chunks: list[dict], asr: list[dict], ocr: list[dict]) -> dict:
        tag_counts = Counter(tag for chunk in chunks for tag in chunk.get("tags", []))
        tags = [tag for tag, _ in tag_counts.most_common(8)]
        chapters = []
        for chapter_index in range(0, len(chunks), 5):
            group = chunks[chapter_index:chapter_index + 5]
            segments = [{
                "id": chunk["id"], "title": chunk["title"], "summary": chunk["summary"],
                "start_time": chunk["start"], "end_time": chunk["end"],
                "subtitle": chunk["asr_text"], "ocr_text": chunk["ocr_text"], "tags": chunk.get("tags", []),
            } for chunk in group]
            chapters.append({
                "id": f"chapter-{len(chapters) + 1}", "title": group[0]["title"],
                "start_time": group[0]["start"], "end_time": group[-1]["end"], "segments": segments,
            })
        summary = "；".join(chunk["summary"] for chunk in chunks[:3]) or f"《{title}》已完成真实 ASR 与 OCR 解析。"
        return {"summary": summary, "tags": tags, "chapters": chapters, "language": language, "asr_count": len(asr), "ocr_count": len(ocr), "mode": "real"}

    def analyze(self, video_id: str, title: str, video: Path, duration: float, progress: Progress) -> dict:
        work = self.analysis_root / video_id
        work.mkdir(parents=True, exist_ok=True)
        audio = work / "audio.wav"
        progress("audio", 5, "正在提取音频")
        self._extract_audio(video, audio)
        progress("asr", 15, f"正在加载 Whisper {self.whisper_model}")
        language, asr = self._transcribe(audio)
        _write_json(work / "asr.json", {"language": language, "segments": asr})
        progress("asr", 50, f"ASR 完成，共 {len(asr)} 段")
        frames = self._extract_frames(video, work / "frames")
        progress("ocr", 55, f"正在识别 {len(frames)} 帧")
        ocr = self._run_ocr(frames, progress)
        _write_json(work / "ocr.json", ocr)
        progress("fusion", 78, "正在融合 ASR 与 OCR 时间轴")
        chunks = self._make_chunks(asr, ocr, duration)
        progress("semantic", 84, "正在生成语义片段")
        chunks = self._enrich(title, chunks)
        _write_json(work / "chunks.json", chunks)
        analysis = self._analysis(title, language, chunks, asr, ocr)
        _write_json(work / "analysis.json", analysis)
        progress("completed", 100, "真实解析完成")
        # Frames can be regenerated and consume significant space.
        shutil.rmtree(work / "frames", ignore_errors=True)
        return analysis


def semantic_search(question: str, videos: list[dict], analysis_root: Path, deepseek: DeepSeekClient | None = None, top_k: int = 5) -> dict:
    candidates = []
    for video in videos:
        path = analysis_root / video["id"] / "chunks.json"
        if not path.exists():
            continue
        for chunk in json.loads(path.read_text(encoding="utf-8")):
            candidates.append({**chunk, "video_id": video["id"], "video_title": video["title"]})
    if not candidates:
        return {"answer": "当前没有可用的真实 ASR/OCR 索引。", "hits": [], "steps": [], "related_questions": []}
    corpus = [_tokens(item["text"]) for item in candidates]
    bm25 = BM25Okapi(corpus)
    scores = np.asarray(bm25.get_scores(_tokens(question)), dtype=float)
    order = np.argsort(scores)[::-1][:min(12, len(candidates))]
    shortlist = [candidates[int(i)] for i in order]
    client = deepseek or DeepSeekClient()
    result = {}
    if client.enabled:
        prompt_items = [{"id": item["id"], "video_id": item["video_id"], "start": item["start"], "end": item["end"], "text": item["text"]} for item in shortlist]
        try:
            result = client.json(
                "你是视频语义检索器。只依据候选ASR/OCR证据回答，不得虚构。输出JSON对象。",
                f"问题：{question}\n候选：{json.dumps(prompt_items, ensure_ascii=False)}\n返回 {{\"answer\":...,\"ranked_ids\":[...],\"steps\":[...],\"related_questions\":[三条]}}",
            )
        except Exception:
            result = {}
    ids = result.get("ranked_ids") or [item["id"] for item in shortlist]
    rank = {item_id: i for i, item_id in enumerate(ids)}
    hits = sorted(shortlist, key=lambda item: rank.get(item["id"], 999))[:top_k]
    answer = result.get("answer") or f"找到 {len(hits)} 个相关片段，最相关内容是：{hits[0].get('summary') or hits[0]['text'][:120]}"
    return {"answer": answer, "hits": hits, "steps": result.get("steps") or [item.get("summary", "") for item in hits[:3]], "related_questions": result.get("related_questions") or ["请总结相关片段", "还有哪些相关内容？", "画面文字中提到了什么？"]}
