from __future__ import annotations

import base64
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path
from typing import Callable

import jieba
import numpy as np
from openai import OpenAI
from PIL import Image, ImageStat
from rank_bm25 import BM25Okapi


Progress = Callable[[str, int, str | None], None]
logger = logging.getLogger("uvicorn.error")


def _log_json(event: str, payload) -> None:
    """Emit readable UTF-8 analysis logs without ever including credentials."""
    try:
        rendered = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        rendered = str(payload)
    logger.info("[VideoSeek][%s] %s", event, rendered)

VIDEO_TYPE_SCHEMAS = {
    "tutorial": ["page", "action", "object", "result"],
    "lecture": ["topic", "claim", "explanation"],
    "interview": ["speaker_intent", "topic", "question_or_opinion", "response"],
    "news": ["subject", "event", "context", "result"],
    "narrative": ["character", "scene", "event", "change_or_result"],
    "sports": ["participant", "action", "state", "result"],
    "scenery": ["subject", "scene", "motion", "visual_change"],
    "general": ["subject", "event_or_claim", "context", "result_or_conclusion"],
}

_SYSTEM_ISSUE_RE = re.compile(
    r"(?:OCR|ASR|VLM|语音识别|文字识别).{0,20}(?:不一致|不准确|错误|冲突|重复|缺失|失败|模糊|置信度|识别出|未识别)",
    re.I,
)


def _public_summary(text: str) -> str:
    sentences = re.split(r"(?<=[。！？；])\s*", (text or "").strip())
    cleaned = [sentence for sentence in sentences if sentence and not _SYSTEM_ISSUE_RE.search(sentence)]
    return "".join(cleaned).strip()


def _public_tags(tags: list) -> list[str]:
    result = []
    for tag in tags or []:
        value = str(tag).strip().lstrip("#").strip()
        if value and not _SYSTEM_ISSUE_RE.search(value) and value.lower() not in {"ocr", "asr", "vlm", "识别错误", "识别问题"} and value not in result:
            result.append(value)
    return result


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
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))


class DeepSeekClient:
    def __init__(self) -> None:
        key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("DEEPSEEK_V3_API_KEY")
        self.enabled = bool(key)
        self.model = os.getenv("DEEPSEEK_MODEL", "deepseek-v3-0324")
        self.base_url = os.getenv("DEEPSEEK_BASE_URL", "https://tokenhub.tencentmaas.com/v1")
        timeout = max(10.0, float(os.getenv("DEEPSEEK_TIMEOUT", "45")))
        self.client = OpenAI(api_key=key, base_url=self.base_url, timeout=timeout, max_retries=0) if key else None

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
        raw = response.choices[0].message.content or "{}"
        _log_json("大模型原始输出/DeepSeek", {"model": self.model, "purpose": "json", "content": raw})
        return _safe_json(raw)

    def json_once(self, system: str, user: str, max_tokens: int = 2000, purpose: str = "json") -> dict:
        """One non-retrying JSON call, used for global semantic segmentation."""
        if not self.client:
            raise RuntimeError("未设置 DEEPSEEK_API_KEY 或 DEEPSEEK_V3_API_KEY")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.1,
            max_tokens=max_tokens,
        )
        raw = response.choices[0].message.content or "{}"
        if purpose == "json":
            purpose = "章节归纳" if "章节" in system else "全局语义分段" if "语义分段" in system else purpose
        _log_json("大模型原始输出/DeepSeek", {"model": self.model, "purpose": purpose, "content": raw})
        return _safe_json(raw)

    def stream_answer(self, question: str, hits: list[dict]):
        if not self.client:
            raise RuntimeError("DeepSeek 未配置")
        evidence = [{
            "video": hit.get("video_title", ""),
            "content": (hit.get("search_text") or hit.get("text") or "")[:1000],
        } for hit in hits[:5]]
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "你是视频检索助手。只依据提供的视频证据直接回答，不得虚构，不提及内部ID、检索实现、时间点或系统诊断。使用简洁自然的中文纯文本。"},
                {"role": "user", "content": f"问题：{question}\n视频证据：{json.dumps(evidence, ensure_ascii=False)}"},
            ],
            temperature=0.1,
            max_tokens=1000,
            stream=True,
        )
        raw_parts: list[str] = []
        try:
            for event in stream:
                content = event.choices[0].delta.content if event.choices else None
                if content:
                    raw_parts.append(content)
                    yield content
        finally:
            _log_json("大模型原始输出/DeepSeek", {
                "model": self.model, "purpose": "视频问答", "content": "".join(raw_parts),
            })


class VLMClient:
    """OpenAI-compatible vision client used only for insufficient text evidence."""

    def __init__(self) -> None:
        key = os.getenv("VLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("DEEPSEEK_V3_API_KEY")
        self.model = os.getenv("VLM_MODEL", "hy-vision-2.0-instruct").strip()
        self.base_url = os.getenv("VLM_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL", "https://tokenhub.tencentmaas.com/v1")
        self.enabled = bool(key and self.model and self.base_url)
        self.timeout = max(10.0, float(os.getenv("VLM_TIMEOUT", "45")))
        self.client = OpenAI(api_key=key, base_url=self.base_url, timeout=self.timeout, max_retries=0) if self.enabled else None

    @staticmethod
    def _image_data(path: Path) -> str:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    def _request(self, frames: list[tuple[float, Path]], asr_text: str, ocr_text: str, context: dict | None = None) -> dict:
        if not self.client:
            raise RuntimeError("VLM 未配置")
        context = context or {}
        content: list[dict] = [{
            "type": "text",
            "text": (
                "你是视频操作理解器。下面是同一短片段按时间排列的关键帧，以及已有 ASR/OCR。"
                "只描述画面中能确认的信息，不得猜测。根据视频类型和缺失字段进行补全。"
                "若 ASR/OCR 与画面冲突，以画面为准并指出冲突。只输出 JSON："
                "{\"visual_summary\":\"...\",\"page\":\"...\",\"actions\":[{\"action\":\"...\",\"object\":\"...\",\"result\":\"...\"}],"
                "\"conflict\":\"\",\"confidence\":0.0}。\n"
                f"ASR：{asr_text or '无'}\nOCR：{ocr_text or '无'}\n"
                f"视频类型：{context.get('video_type', 'general')}\n待补字段：{', '.join(context.get('missing_fields', [])) or '通用视觉信息'}\n"
                f"关键帧时间：{', '.join(f'{seconds:.1f}s' for seconds, _ in frames)} /no_think"
            ),
        }]
        content.extend({"type": "image_url", "image_url": {"url": self._image_data(path)}} for _, path in frames)
        kwargs = dict(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            temperature=0.1,
            max_tokens=600,
        )
        if self.model.lower().startswith("qwen"):
            kwargs["extra_body"] = {"enable_thinking": False}
        response = self.client.chat.completions.create(**kwargs)
        raw = response.choices[0].message.content or "{}"
        result = _safe_json(raw)
        result["_raw_model_output"] = raw
        return result

    def analyze(self, frames: list[tuple[float, Path]], asr_text: str, ocr_text: str, context: dict | None = None) -> dict:
        """Run remote vision in a killable subprocess so it cannot block the queue."""
        if not self.enabled:
            raise RuntimeError("VLM 未配置")
        with tempfile.TemporaryDirectory(prefix="vlm-") as folder:
            request_path, output_path = Path(folder) / "request.json", Path(folder) / "output.json"
            _write_json(request_path, {
                "frames": [{"time": seconds, "path": str(path)} for seconds, path in frames],
                "asr_text": asr_text,
                "ocr_text": ocr_text,
                "context": context or {},
            })
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("vlm_worker.py")), str(request_path), str(output_path)],
                check=True, capture_output=True, timeout=self.timeout + 5,
            )
            result = json.loads(output_path.read_text(encoding="utf-8"))
            raw = result.pop("_raw_model_output", json.dumps(result, ensure_ascii=False))
            _log_json("大模型原始输出/VLM", {"model": self.model, "purpose": "关键帧补全", "content": raw})
            return result


class RealVideoAnalyzer:
    _model = None
    _model_lock = threading.Lock()

    def __init__(self, analysis_root: Path):
        self.analysis_root = analysis_root
        self.whisper_model = os.getenv("WHISPER_MODEL", "small")
        self.frame_interval = max(2.0, float(os.getenv("OCR_FRAME_INTERVAL", "5")))
        self.deepseek = DeepSeekClient()
        self.vlm = VLMClient()
        self.vlm_max_segments = max(0, int(os.getenv("VLM_MAX_SEGMENTS", "6")))
        self.vlm_frames_per_segment = max(1, min(6, int(os.getenv("VLM_FRAMES_PER_SEGMENT", "3"))))
        self.vlm_visual_span = max(4.0, float(os.getenv("VLM_VISUAL_SEGMENT_SECONDS", "8")))
        self.vlm_frame_interval = max(1.0, float(os.getenv("VLM_FRAME_INTERVAL", "2")))
        self.semantic_max_segments = max(2, min(30, int(os.getenv("SEMANTIC_MAX_SEGMENTS", "10"))))
        self.chapter_max_count = max(1, min(15, int(os.getenv("CHAPTER_MAX_COUNT", "8"))))

    def _whisper(self):
        with self._model_lock:
            if self.__class__._model is None:
                from faster_whisper import WhisperModel
                self.__class__._model = WhisperModel(self.whisper_model, device="cpu", compute_type="int8")
        return self.__class__._model

    def _extract_audio(self, video: Path, target: Path) -> None:
        cmd = ["ffmpeg", "-y", "-i", str(video), "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(target)]
        subprocess.run(cmd, check=True, capture_output=True, timeout=3600)

    def _transcribe(self, audio: Path, duration: float, progress: Progress) -> tuple[str, list[dict]]:
        segments, info = self._whisper().transcribe(
            str(audio), beam_size=5, vad_filter=True,
            initial_prompt="请输出带有正确标点的中文句子。技术术语和英文名称保留原文。",
        )
        result = []
        for index, segment in enumerate(segments, 1):
            text = segment.text.strip()
            if text:
                result.append({"start": round(float(segment.start), 3), "end": round(float(segment.end), 3), "text": text})
            # Besides reporting real progress, this callback is a cancellation
            # checkpoint. It prevents a deleted long video from blocking the queue.
            ratio = min(1.0, float(segment.end) / max(duration, 1.0))
            percent = min(49, 16 + int(ratio * 33))
            progress("asr", percent, f"ASR 转写中，已处理到 {segment.end:.1f} 秒（{index} 段）")
        return info.language, result

    def _extract_frames(self, video: Path, folder: Path, interval: float | None = None, start: float | None = None, end: float | None = None) -> list[Path]:
        folder.mkdir(parents=True, exist_ok=True)
        interval = interval or self.frame_interval
        cmd = ["ffmpeg", "-y"]
        if start is not None:
            cmd += ["-ss", str(max(0.0, start))]
        cmd += ["-i", str(video)]
        if start is not None and end is not None:
            cmd += ["-t", str(max(0.1, end - start))]
        cmd += ["-vf", f"fps=1/{interval},scale=960:-2", "-q:v", "4", str(folder / "%08d.jpg")]
        subprocess.run(cmd, check=True, capture_output=True, timeout=3600)
        return sorted(folder.glob("*.jpg"))

    def _run_ocr(self, frames: list[Path], progress: Progress) -> list[dict]:
        if not frames:
            return []
        work = frames[0].parent.parent
        manifest, output = work / "ocr_manifest.json", work / "ocr_worker_output.json"
        _write_json(manifest, [str(frame) for frame in frames])
        progress("ocr", 58, f"OCR 子进程正在识别 {len(frames)} 帧")
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name("ocr_worker.py")), str(manifest), str(output), str(self.frame_interval)],
            check=True, capture_output=True, timeout=7200,
        )
        progress("ocr", 75, "OCR 识别完成")
        return json.loads(output.read_text(encoding="utf-8"))

    def _make_chunks(self, asr: list[dict], ocr: list[dict], duration: float) -> list[dict]:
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
        if not chunks and duration > 0:
            # No speech and no readable text: create visual-only candidates so
            # the conditional VLM still has timeline windows to inspect.
            visual_span = self.vlm_visual_span
            start = 0.0
            while start < duration:
                end = min(duration, start + visual_span)
                chunks.append({
                    "id": f"chunk-{len(chunks) + 1}", "start": start, "end": end,
                    "asr_text": "", "ocr_text": "", "text": "", "visual_only": True,
                })
                start = end
        return chunks

    @staticmethod
    def _chunk(index: int, parts: list[dict], ocr: list[dict]) -> dict:
        start, end = parts[0]["start"], parts[-1]["end"]
        # A sampled frame can precede the first spoken word by several seconds.
        ocr_text = " ".join(item["text"] for item in ocr if start - 10 <= item["time"] <= end + 5)
        asr_text = " ".join(item["text"] for item in parts)
        return {"id": f"chunk-{index + 1}", "start": start, "end": end, "asr_text": asr_text, "ocr_text": ocr_text, "text": f"{asr_text} {ocr_text}".strip()}

    @staticmethod
    def _classify_video_type(title: str, asr: list[dict], ocr: list[dict]) -> dict:
        """Classify the entire video once from global evidence."""
        asr_text = " ".join(item.get("text", "") for item in asr)
        ocr_text = " ".join(item.get("text", "") for item in ocr)
        text = f"{title} {asr_text} {ocr_text}".lower()
        scores = {kind: 0.0 for kind in VIDEO_TYPE_SCHEMAS}

        def hits(words: tuple[str, ...]) -> int:
            return sum(text.count(word) for word in words)

        scores["tutorial"] = hits(("点击", "选择", "输入", "保存", "设置", "教程", "演示", "步骤", "click", "select", "tutorial")) * 1.4
        scores["lecture"] = hits(("课程", "知识", "概念", "原理", "首先", "其次", "因此", "例如", "总结", "lecture"))
        scores["interview"] = hits(("采访", "访谈", "请问", "主持人", "嘉宾", "怎么看", "interview")) * 1.5 + text.count("？")
        scores["news"] = hits(("新闻", "记者", "报道", "消息", "现场", "据悉", "发生", "news")) * 1.5
        scores["narrative"] = hits(("剧情", "故事", "角色", "后来", "突然", "于是", "电影", "短剧")) * 1.3
        scores["sports"] = hits(("比赛", "球员", "进球", "得分", "赛场", "运动员", "冠军", "sports")) * 1.7
        scores["scenery"] = hits(("风景", "景色", "自然", "航拍", "延时", "旅行", "scenery")) * 1.5
        if len(asr_text) >= 80:
            scores["lecture"] += 1.0
        best = max(scores, key=scores.get)
        if scores[best] <= 0:
            best = "general"
        total = sum(max(score, 0) for score in scores.values()) or 1.0
        confidence = round(min(0.98, max(0.35, scores[best] / total)), 3) if best != "general" else 0.35
        return {"video_type": best, "type_confidence": confidence, "sufficiency_schema": VIDEO_TYPE_SCHEMAS[best], "classification_source": "global_asr_ocr_title"}

    @staticmethod
    def _assess_segment_sufficiency(chunk: dict, video_type: str) -> dict:
        """Apply one global video schema to every segment in that video."""
        asr = re.sub(r"\s+", "", chunk.get("asr_text", ""))
        ocr = re.sub(r"\s+", "", chunk.get("ocr_text", ""))
        vlm = re.sub(r"\s+", "", chunk.get("vlm_text", ""))
        text = f"{asr}{ocr}{vlm}".lower()
        length = len(text)
        slots: dict[str, bool]
        if video_type == "tutorial":
            slots = {
                "page": len(ocr) >= 5 or any(x in text for x in ("页面", "界面", "窗口", "弹窗", "菜单")),
                "action": any(x in text for x in ("点击", "选择", "输入", "打开", "关闭", "切换", "拖拽", "上传", "保存", "删除")),
                "object": len(ocr) >= 3 or length >= 30,
                "result": any(x in text for x in ("完成", "成功", "显示", "出现", "跳转", "生成", "结果")),
            }
        elif video_type == "lecture":
            slots = {"topic": length >= 15, "claim": length >= 28, "explanation": length >= 55 or any(x in text for x in ("因为", "因此", "例如", "也就是", "意味着"))}
        elif video_type == "interview":
            slots = {"speaker_intent": len(asr) >= 15, "topic": length >= 20, "question_or_opinion": "？" in chunk.get("asr_text", "") or length >= 35, "response": length >= 55}
        elif video_type == "news":
            slots = {"subject": length >= 12, "event": len(asr) >= 25, "context": len(asr) >= 45 or len(ocr) >= 10, "result": any(x in text for x in ("目前", "导致", "结果", "已经", "将会")) or len(asr) >= 70}
        elif video_type == "narrative":
            slots = {"character": length >= 10, "scene": len(ocr) >= 5 or bool(vlm), "event": len(asr) >= 25 or bool(vlm), "change_or_result": any(x in text for x in ("后来", "突然", "于是", "最终", "结果")) or len(asr) >= 60}
        elif video_type == "sports":
            slots = {"participant": length >= 10, "action": len(asr) >= 15 or bool(vlm), "state": length >= 25, "result": any(x in text for x in ("得分", "进球", "获胜", "领先", "结束")) or bool(vlm)}
        elif video_type == "scenery":
            slots = {"subject": bool(vlm) or len(ocr) >= 5, "scene": bool(vlm), "motion": bool(vlm), "visual_change": bool(vlm)}
        else:
            slots = {"subject": length >= 12, "event_or_claim": len(asr) >= 25 or bool(vlm), "context": length >= 40, "result_or_conclusion": len(asr) >= 60 or bool(vlm)}
        missing = [field for field, present in slots.items() if not present]
        score = round((len(slots) - len(missing)) / max(len(slots), 1), 3)
        threshold = 0.66 if video_type in {"lecture", "interview", "general"} else 0.75
        return {"sufficient": score >= threshold, "score": score, "missing_fields": missing, "schema": list(slots)}

    def _select_keyframes(self, frames: list[Path], start: float, end: float, interval: float | None = None, origin: float = 0.0) -> list[tuple[float, Path]]:
        candidates: list[tuple[float, Path, np.ndarray]] = []
        interval = interval or self.frame_interval
        for frame in frames:
            seconds = max(0.0, origin + (int(frame.stem) - 1) * interval)
            if seconds < max(0.0, start - interval) or seconds > end + interval:
                continue
            try:
                with Image.open(frame) as image:
                    gray = image.convert("L").resize((16, 16), Image.Resampling.LANCZOS)
                    stat = ImageStat.Stat(gray)
                    if stat.mean[0] < 10 or stat.stddev[0] < 4:  # black or nearly uniform frame
                        continue
                    pixels = np.asarray(gray, dtype=np.float32)
                    signature = pixels > pixels.mean()
            except (OSError, ValueError):
                continue
            if candidates and np.mean(signature != candidates[-1][2]) < 0.08:
                continue
            candidates.append((seconds, frame, signature))
        if len(candidates) <= self.vlm_frames_per_segment:
            return [(seconds, path) for seconds, path, _ in candidates]
        indexes = np.linspace(0, len(candidates) - 1, self.vlm_frames_per_segment, dtype=int)
        return [(candidates[int(index)][0], candidates[int(index)][1]) for index in indexes]

    def _apply_vlm(self, chunks: list[dict], frames: list[Path], video: Path, work: Path, video_profile: dict, progress: Progress) -> list[dict]:
        video_type = video_profile["video_type"]
        for chunk in chunks:
            chunk["sufficiency_before_vlm"] = self._assess_segment_sufficiency(chunk, video_type)
            assessment = chunk["sufficiency_before_vlm"]
            log_payload = {
                "segment_id": chunk["id"], "start": chunk["start"], "end": chunk["end"],
                "video_type": video_type, "asr_chars": len(chunk.get("asr_text", "")),
                "ocr_chars": len(chunk.get("ocr_text", "")), "sufficient": assessment["sufficient"],
                "score": assessment["score"], "missing_fields": assessment["missing_fields"],
                "asr_preview": chunk.get("asr_text", "")[:200], "ocr_preview": chunk.get("ocr_text", "")[:200],
            }
            _log_json("ASR/OCR信息充分性", log_payload)
            if not assessment["sufficient"]:
                _log_json("信息不足片段", {
                    "segment_id": chunk["id"], "time_range": [chunk["start"], chunk["end"]],
                    "missing_fields": assessment["missing_fields"], "schema": assessment["schema"],
                })
        if not self.vlm.enabled or self.vlm_max_segments == 0:
            for chunk in chunks:
                chunk["sufficiency_after_vlm"] = chunk["sufficiency_before_vlm"]
            return chunks
        candidates = [chunk for chunk in chunks if not chunk["sufficiency_before_vlm"]["sufficient"]]
        if len(candidates) > self.vlm_max_segments:
            indexes = np.linspace(0, len(candidates) - 1, self.vlm_max_segments, dtype=int)
            pending = [candidates[int(index)] for index in indexes]
        else:
            pending = candidates
        for index, chunk in enumerate(pending, 1):
            dense_start = max(0.0, chunk["start"] - self.vlm_frame_interval)
            dense_end = chunk["end"] + self.vlm_frame_interval
            try:
                dense_frames = self._extract_frames(
                    video, work / "vlm_frames" / chunk["id"],
                    interval=self.vlm_frame_interval, start=dense_start, end=dense_end,
                )
                selected = self._select_keyframes(
                    dense_frames, chunk["start"], chunk["end"],
                    interval=self.vlm_frame_interval, origin=dense_start,
                )
            except (OSError, subprocess.SubprocessError):
                selected = self._select_keyframes(frames, chunk["start"], chunk["end"])
            if not selected:
                _log_json("VLM跳过", {"segment_id": chunk["id"], "reason": "未筛选到可用关键帧"})
                continue
            progress("vlm", min(88, 78 + int(index / max(len(pending), 1) * 10)), f"VLM 正在补充第 {index}/{len(pending)} 个信息不足片段")
            try:
                result = self.vlm.analyze(
                    selected, chunk.get("asr_text", ""), chunk.get("ocr_text", ""),
                    {"video_type": video_type, "missing_fields": chunk["sufficiency_before_vlm"]["missing_fields"]},
                )
            except Exception as exc:
                chunk["vlm_status"] = "failed"
                _log_json("VLM调用失败", {"segment_id": chunk["id"], "error": str(exc)})
                progress("vlm", 88, "VLM 暂不可用，已降级为 ASR/OCR 结果")
                break
            actions = result.get("actions") if isinstance(result.get("actions"), list) else []
            action_text = "；".join(
                "，".join(str(item.get(key, "")).strip() for key in ("action", "object", "result") if str(item.get(key, "")).strip())
                for item in actions if isinstance(item, dict)
            )
            parts = [str(result.get(key, "")).strip() for key in ("visual_summary", "page")]
            chunk["vlm_text"] = "；".join(part for part in [*parts, action_text] if part)
            chunk["vlm"] = result
            if str(result.get("conflict", "")).strip():
                chunk.setdefault("diagnostics", {})["vlm_conflict"] = str(result["conflict"]).strip()
            chunk["vlm_status"] = "used"
            chunk["vlm_frame_times"] = [seconds for seconds, _ in selected]
            chunk["text"] = " ".join(filter(None, [chunk.get("asr_text"), chunk.get("ocr_text"), chunk.get("vlm_text")]))
            chunk["sufficiency_after_vlm"] = self._assess_segment_sufficiency(chunk, video_type)
            _log_json("VLM补全后信息充分性", {
                "segment_id": chunk["id"], **chunk["sufficiency_after_vlm"],
            })
        for chunk in chunks:
            chunk.setdefault("sufficiency_after_vlm", self._assess_segment_sufficiency(chunk, video_type))
        return chunks

    def _enrich(self, title: str, chunks: list[dict], video_profile: dict) -> list[dict]:
        def local_chunk(chunk: dict, index: int) -> dict:
            source = " ".join(filter(None, [chunk.get("asr_text"), chunk.get("ocr_text"), chunk.get("vlm_text")]))
            chunk = {**chunk, "id": f"segment-{index}"}
            if source:
                chunk.update(title=source[:24], summary=source[:100], tags=[])
            else:
                chunk.update(title="无可识别内容", summary="该片段未检测到语音、画面文字或可用的视觉描述。", tags=[], no_evidence=True)
            chunk["search_text"] = " ".join([chunk["title"], chunk["summary"], source]).strip()
            return chunk

        if not self.deepseek.enabled or not chunks:
            return [local_chunk(chunk, index) for index, chunk in enumerate(chunks, 1)]

        payload = [{
            "id": chunk["id"], "start": chunk["start"], "end": chunk["end"],
            "asr": chunk.get("asr_text", "")[:500], "ocr": chunk.get("ocr_text", "")[:300],
            "visual": chunk.get("vlm_text", "")[:300],
        } for chunk in chunks if chunk.get("text", "").strip()]
        if not payload:
            return [local_chunk(chunk, index) for index, chunk in enumerate(chunks, 1)]
        system = (
            "你是专业视频剪辑与内容分析助手。根据按时间排序的候选片段进行全局语义分段，只能合并相邻候选，不能改变事实或虚构。"
            "每个最终片段返回 source_ids、title、summary、tags。摘要和标签只描述视频内容，禁止提及 OCR/ASR/VLM、识别错误、冲突、置信度或系统诊断。只输出JSON对象。"
        )
        user = (
            f"视频标题：{title}\n视频类型：{video_profile['video_type']}\n"
            f"请按主题连贯性分成不超过 {self.semantic_max_segments} 个片段。片段长度尽量均衡，单段尽量不超过总时长30%，但主题连贯优先。"
            "返回 {\"segments\":[{\"source_ids\":[\"chunk-1\"],\"title\":\"...\",\"summary\":\"...\",\"tags\":[\"...\"]}]}。"
            f"\n候选片段：{json.dumps(payload, ensure_ascii=False)}"
        )
        try:
            proposed = self.deepseek.json_once(system, user, max_tokens=2400).get("segments", [])
        except Exception as exc:
            _log_json("DeepSeek调用失败", {"purpose": "全局语义分段", "error": str(exc)})
            proposed = []
        index_by_id = {chunk["id"]: index for index, chunk in enumerate(chunks)}
        used: set[str] = set()
        merged: list[dict] = []
        for item in proposed[:self.semantic_max_segments]:
            source_ids = [str(value) for value in item.get("source_ids", []) if str(value) in index_by_id and str(value) not in used]
            indexes = sorted(index_by_id[value] for value in source_ids)
            if not indexes or indexes != list(range(indexes[0], indexes[-1] + 1)):
                continue
            selected = [chunks[index] for index in indexes]
            used.update(chunk["id"] for chunk in selected)
            asr_text = " ".join(chunk.get("asr_text", "") for chunk in selected).strip()
            ocr_text = " ".join(dict.fromkeys(chunk.get("ocr_text", "") for chunk in selected if chunk.get("ocr_text")))
            vlm_text = " ".join(dict.fromkeys(chunk.get("vlm_text", "") for chunk in selected if chunk.get("vlm_text")))
            summary = _public_summary(str(item.get("summary", ""))) or (asr_text or ocr_text or vlm_text)[:100]
            merged_chunk = {
                "id": f"segment-{len(merged) + 1}", "source_ids": [chunk["id"] for chunk in selected],
                "start": selected[0]["start"], "end": selected[-1]["end"],
                "asr_text": asr_text, "ocr_text": ocr_text, "vlm_text": vlm_text,
                "text": " ".join(filter(None, [asr_text, ocr_text, vlm_text])),
                "title": str(item.get("title") or summary[:24] or "视频片段"),
                "summary": summary, "tags": _public_tags(item.get("tags") or []),
                "vlm_status": "used" if any(chunk.get("vlm_status") == "used" for chunk in selected) else None,
            }
            merged_chunk["sufficiency_after_vlm"] = self._assess_segment_sufficiency(merged_chunk, video_profile["video_type"])
            merged.append(merged_chunk)
        for chunk in chunks:
            if chunk["id"] not in used:
                merged.append(local_chunk(chunk, len(merged) + 1))
        merged.sort(key=lambda chunk: chunk["start"])
        for index, chunk in enumerate(merged, 1):
            chunk["id"] = f"segment-{index}"
            chunk["search_text"] = " ".join([
                chunk.get("title", ""), chunk.get("summary", ""), " ".join(chunk.get("tags", [])),
                chunk.get("asr_text", ""), chunk.get("ocr_text", ""), chunk.get("vlm_text", ""),
            ]).strip()
        return merged

    @staticmethod
    def _segment_view(chunk: dict) -> dict:
        return {
            "id": chunk["id"], "title": chunk["title"], "summary": chunk["summary"],
            "start_time": chunk["start"], "end_time": chunk["end"],
            "subtitle": chunk["asr_text"], "ocr_text": chunk["ocr_text"],
            "vlm_text": chunk.get("vlm_text", ""), "tags": chunk.get("tags", []),
            "sufficiency": chunk.get("sufficiency_after_vlm", {}),
        }

    def _fallback_chapters(self, chunks: list[dict]) -> list[dict]:
        """Deterministic fallback used only when chapter summarization is unavailable."""
        if not chunks:
            return []
        chapter_count = min(self.chapter_max_count, max(1, len(chunks) // 2))
        base_size, larger_groups = divmod(len(chunks), chapter_count)
        chapters = []
        offset = 0
        for chapter_index in range(chapter_count):
            group_size = base_size + (1 if chapter_index < larger_groups else 0)
            group = chunks[offset:offset + group_size]
            offset += group_size
            summary = _public_summary("；".join(chunk.get("summary", "") for chunk in group))
            chapters.append({
                "id": f"chapter-{len(chapters) + 1}",
                "title": group[0].get("title") or f"章节 {len(chapters) + 1}",
                "summary": summary or f"本章包含 {len(group)} 个语义片段。",
                "start_time": group[0]["start"], "end_time": group[-1]["end"],
                "segment_ids": [chunk["id"] for chunk in group],
                "segments": [self._segment_view(chunk) for chunk in group],
                "generated_by": "local_fallback",
            })
        return chapters

    def _summarize_chapters(self, title: str, chunks: list[dict], video_profile: dict) -> list[dict]:
        """Use one LLM call to group adjacent semantic segments into summarized chapters."""
        if not chunks or not self.deepseek.enabled:
            return self._fallback_chapters(chunks)
        payload = [{
            "id": chunk["id"], "start": chunk["start"], "end": chunk["end"],
            "title": chunk.get("title", ""), "summary": chunk.get("summary", ""),
            "tags": _public_tags(chunk.get("tags", [])),
        } for chunk in chunks]
        system = (
            "你是专业的视频内容编排助手。请将按时间排序的语义片段归纳为章节。"
            "章节只能包含时间上连续的片段；每个片段必须且只能出现一次；不得改变片段顺序。"
            "章节标题和摘要只描述视频内容，不得提及OCR、ASR、VLM、识别过程、系统诊断或内部ID。"
            "相邻且主题一致的片段应放在同一章节，每章可包含多个片段。只输出JSON对象。"
        )
        user = (
            f"视频标题：{title}\n视频类型：{video_profile['video_type']}\n"
            f"请划分为不超过 {self.chapter_max_count} 个章节。除非视频只有一个片段或主题明确独立，否则每章尽量包含2个以上片段。"
            "返回 {\"chapters\":[{\"segment_ids\":[\"segment-1\",\"segment-2\"],\"title\":\"...\",\"summary\":\"...\"}]}。"
            f"\n语义片段：{json.dumps(payload, ensure_ascii=False)}"
        )
        try:
            proposed = self.deepseek.json_once(system, user, max_tokens=1800).get("chapters", [])
        except Exception as exc:
            _log_json("DeepSeek调用失败", {"purpose": "章节归纳", "error": str(exc)})
            return self._fallback_chapters(chunks)

        expected_ids = [chunk["id"] for chunk in chunks]
        index_by_id = {chunk_id: index for index, chunk_id in enumerate(expected_ids)}
        normalized: list[tuple[dict, list[str]]] = []
        flattened: list[str] = []
        if not isinstance(proposed, list) or not proposed or len(proposed) > self.chapter_max_count:
            return self._fallback_chapters(chunks)
        for item in proposed:
            if not isinstance(item, dict):
                return self._fallback_chapters(chunks)
            segment_ids = [str(value) for value in item.get("segment_ids", [])]
            if not segment_ids or any(value not in index_by_id for value in segment_ids):
                return self._fallback_chapters(chunks)
            indexes = [index_by_id[value] for value in segment_ids]
            if indexes != list(range(indexes[0], indexes[0] + len(indexes))):
                return self._fallback_chapters(chunks)
            normalized.append((item, segment_ids))
            flattened.extend(segment_ids)
        if flattened != expected_ids:
            return self._fallback_chapters(chunks)

        chunk_by_id = {chunk["id"]: chunk for chunk in chunks}
        chapters = []
        for item, segment_ids in normalized:
            group = [chunk_by_id[value] for value in segment_ids]
            fallback_summary = "；".join(chunk.get("summary", "") for chunk in group)
            summary = _public_summary(str(item.get("summary", ""))) or _public_summary(fallback_summary)
            proposed_title = str(item.get("title", "")).strip()
            if _SYSTEM_ISSUE_RE.search(proposed_title):
                proposed_title = ""
            chapters.append({
                "id": f"chapter-{len(chapters) + 1}",
                "title": proposed_title or group[0].get("title") or f"章节 {len(chapters) + 1}",
                "summary": summary or f"本章包含 {len(group)} 个语义片段。",
                "start_time": group[0]["start"], "end_time": group[-1]["end"],
                "segment_ids": segment_ids,
                "segments": [self._segment_view(chunk) for chunk in group],
                "generated_by": "llm",
            })
        return chapters

    @staticmethod
    def _analysis(title: str, language: str, chunks: list[dict], chapters: list[dict], asr: list[dict], ocr: list[dict], video_profile: dict) -> dict:
        tag_counts = Counter(tag for chunk in chunks for tag in _public_tags(chunk.get("tags", [])))
        tags = [tag for tag, _ in tag_counts.most_common(8)]
        summary = _public_summary("；".join(chunk["summary"] for chunk in chunks[:3])) or f"《{title}》暂无足够内容生成摘要。"
        return {"summary": summary, "tags": tags, "chapters": chapters, **video_profile, "language": language, "asr_count": len(asr), "ocr_count": len(ocr), "vlm_count": sum(1 for chunk in chunks if chunk.get("vlm_status") == "used"), "mode": "real"}

    def analyze(self, video_id: str, title: str, video: Path, duration: float, progress: Progress) -> dict:
        work = self.analysis_root / video_id
        work.mkdir(parents=True, exist_ok=True)
        audio = work / "audio.wav"
        progress("audio", 5, "正在提取音频")
        self._extract_audio(video, audio)
        progress("asr", 15, f"正在加载 Whisper {self.whisper_model}")
        language, asr = self._transcribe(audio, duration, progress)
        _write_json(work / "asr.json", {"language": language, "segments": asr})
        progress("asr", 50, f"ASR 完成，共 {len(asr)} 段")
        frames = self._extract_frames(video, work / "frames")
        progress("ocr", 55, f"正在识别 {len(frames)} 帧")
        ocr = self._run_ocr(frames, progress)
        _write_json(work / "ocr.json", ocr)
        progress("classification", 77, "正在根据全量 ASR/OCR 判断视频类型")
        video_profile = self._classify_video_type(title, asr, ocr)
        _log_json("视频分类", {
            "video_id": video_id, "title": title, **video_profile,
            "asr_segment_count": len(asr), "ocr_frame_count": len(ocr),
        })
        _write_json(work / "video_profile.json", video_profile)
        progress("fusion", 78, "正在融合 ASR 与 OCR 时间轴")
        chunks = self._make_chunks(asr, ocr, duration)
        chunks = self._apply_vlm(chunks, frames, video, work, video_profile, progress)
        progress("semantic", 89, "DeepSeek 正在进行全局语义分段")
        chunks = self._enrich(title, chunks, video_profile)
        _write_json(work / "chunks.json", chunks)
        progress("chapters", 95, "DeepSeek 正在归纳章节结构")
        chapters = self._summarize_chapters(title, chunks, video_profile)
        analysis = self._analysis(title, language, chunks, chapters, asr, ocr, video_profile)
        _write_json(work / "analysis.json", analysis)
        progress("completed", 100, "真实解析完成")
        # Frames can be regenerated and consume significant space.
        shutil.rmtree(work / "frames", ignore_errors=True)
        shutil.rmtree(work / "vlm_frames", ignore_errors=True)
        return analysis


def _expand_query_local(question: str) -> str:
    groups = [
        ("草地", "草坪", "绿地", "农田", "田野", "牧场", "草原"),
        ("创建", "新建", "建立", "初始化"),
        ("删除", "移除", "清除"),
        ("上传", "导入", "添加", "载入"),
        ("下载", "导出", "保存"),
        ("登录", "登入", "认证"),
        ("设置", "配置", "选项", "参数"),
        ("错误", "失败", "异常", "问题", "故障"),
    ]
    cleaned = re.sub(r"有没有|是否有|是否|请问|帮我|查找|搜索|相关的?|视频|片段|内容", " ", question)
    expanded = [cleaned]
    lowered = question.lower()
    for group in groups:
        if any(term.lower() in lowered for term in group):
            expanded.extend(group)
    return " ".join(expanded)


def semantic_search(question: str, videos: list[dict], analysis_root: Path, deepseek: DeepSeekClient | None = None, top_k: int = 5) -> dict:
    """Local-only retrieval. DeepSeek is called once later for streamed answering."""
    candidates = []
    for video in videos:
        path = analysis_root / video["id"] / "chunks.json"
        if path.exists():
            for chunk in json.loads(path.read_text(encoding="utf-8")):
                if chunk.get("no_evidence"):
                    continue
                candidates.append({
                    **chunk,
                    "video_id": video["id"], "video_title": video["title"],
                    "candidate_id": f"{video['id']}:{chunk['id']}",
                })
        elif video.get("analysis"):
            analysis = json.loads(video["analysis"]) if isinstance(video["analysis"], str) else video["analysis"]
            for chapter in analysis.get("chapters", []):
                for segment in chapter.get("segments", []):
                    text = " ".join(str(segment.get(key, "")) for key in ("title", "summary", "subtitle", "ocr_text", "vlm_text"))
                    candidates.append({
                        "id": segment["id"], "candidate_id": f"{video['id']}:{segment['id']}",
                        "video_id": video["id"], "video_title": video["title"],
                        "start": segment.get("start_time", 0), "end": segment.get("end_time", 0),
                        "title": segment.get("title", "视频片段"), "summary": segment.get("summary", ""),
                        "text": text, "search_text": text,
                    })
    if not candidates:
        return {"answer": "当前没有可检索的视频内容。", "hits": [], "steps": [], "related_questions": []}
    expanded_question = _expand_query_local(question)
    corpus = [_tokens(item.get("search_text") or item["text"]) for item in candidates]
    bm25 = BM25Okapi(corpus)
    stop_tokens = {"的", "了", "是", "有", "没有", "有没有", "是否", "相关", "视频", "片段", "内容", "请问", "哪些", "一个", "一下", "帮我", "查找", "搜索"}
    query_tokens = [token for token in _tokens(expanded_question) if token not in stop_tokens and token.strip()]
    scores = np.maximum(np.asarray(bm25.get_scores(query_tokens), dtype=float), 0)
    query_set = set(query_tokens)
    lexical_overlap = np.asarray([len(query_set.intersection(tokens)) for tokens in corpus], dtype=float)
    scores += lexical_overlap
    order = np.argsort(scores)[::-1]
    hits = [candidates[int(index)] for index in order if scores[int(index)] > 0][:top_k]
    if not hits:
        return {"answer": "没有找到与问题明确相关的视频片段。", "hits": [], "steps": [], "related_questions": ["可以换一个关键词重新搜索吗？"]}
    steps = [f"检索到《{item['video_title']}》中的相关内容：{(item.get('summary') or item.get('text', ''))[:80]}" for item in hits[:3]]
    return {
        "answer": f"找到 {len(hits)} 个相关视频片段。",
        "hits": hits, "steps": steps,
        "related_questions": ["请总结最相关的视频内容", "还有哪些相关细节？", "是否有其他相关视频？"],
    }
