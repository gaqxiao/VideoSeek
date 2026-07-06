from __future__ import annotations

import base64
import json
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


class VLMClient:
    """OpenAI-compatible vision client used only for insufficient text evidence."""

    def __init__(self) -> None:
        key = os.getenv("VLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("DEEPSEEK_V3_API_KEY")
        self.model = os.getenv("VLM_MODEL", "qwen3.5-plus").strip()
        self.base_url = os.getenv("VLM_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL", "https://tokenhub.tencentmaas.com/v1")
        self.enabled = bool(key and self.model and self.base_url)
        self.timeout = max(10.0, float(os.getenv("VLM_TIMEOUT", "45")))
        self.client = OpenAI(api_key=key, base_url=self.base_url, timeout=self.timeout, max_retries=0) if self.enabled else None

    @staticmethod
    def _image_data(path: Path) -> str:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    def _request(self, frames: list[tuple[float, Path]], asr_text: str, ocr_text: str) -> dict:
        if not self.client:
            raise RuntimeError("VLM 未配置")
        content: list[dict] = [{
            "type": "text",
            "text": (
                "你是视频操作理解器。下面是同一短片段按时间排列的关键帧，以及已有 ASR/OCR。"
                "只描述画面中能确认的信息，不得猜测。重点补全：用户动作、操作对象、界面/页面、动作结果、页面跳转或弹窗。"
                "若 ASR/OCR 与画面冲突，以画面为准并指出冲突。只输出 JSON："
                "{\"visual_summary\":\"...\",\"page\":\"...\",\"actions\":[{\"action\":\"...\",\"object\":\"...\",\"result\":\"...\"}],"
                "\"conflict\":\"\",\"confidence\":0.0}。\n"
                f"ASR：{asr_text or '无'}\nOCR：{ocr_text or '无'}\n"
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
        return _safe_json(response.choices[0].message.content or "{}")

    def analyze(self, frames: list[tuple[float, Path]], asr_text: str, ocr_text: str) -> dict:
        """Run remote vision in a killable subprocess so it cannot block the queue."""
        if not self.enabled:
            raise RuntimeError("VLM 未配置")
        with tempfile.TemporaryDirectory(prefix="vlm-") as folder:
            request_path, output_path = Path(folder) / "request.json", Path(folder) / "output.json"
            _write_json(request_path, {
                "frames": [{"time": seconds, "path": str(path)} for seconds, path in frames],
                "asr_text": asr_text,
                "ocr_text": ocr_text,
            })
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("vlm_worker.py")), str(request_path), str(output_path)],
                check=True, capture_output=True, timeout=self.timeout + 5,
            )
            return json.loads(output_path.read_text(encoding="utf-8"))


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
    def _needs_vlm(chunk: dict) -> bool:
        """Conservative local gate: a complete spoken step should never call VLM."""
        asr = re.sub(r"\s+", "", chunk.get("asr_text", ""))
        ocr = re.sub(r"\s+", "", chunk.get("ocr_text", ""))
        combined = f"{asr}{ocr}".lower()
        action_words = ("点击", "选择", "输入", "打开", "关闭", "切换", "拖拽", "上传", "下载", "创建", "删除", "勾选", "进入", "返回", "保存", "提交", "click", "select", "open", "save", "upload")
        result_words = ("完成", "成功", "显示", "出现", "跳转", "进入", "生成", "得到", "结果", "页面", "弹窗", "窗口", "success", "result", "page")
        has_action = any(word in combined for word in action_words)
        has_result = any(word in combined for word in result_words)
        if len(asr) >= 45:
            return False
        if len(asr) >= 24 and len(ocr) >= 8:
            return False
        if len(asr) >= 20 and has_action and (has_result or len(ocr) >= 5):
            return False
        return len(asr) < 24 or len(ocr) < 8 or not (has_action and has_result)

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

    def _apply_vlm(self, chunks: list[dict], frames: list[Path], video: Path, work: Path, progress: Progress) -> list[dict]:
        if not self.vlm.enabled or self.vlm_max_segments == 0:
            return chunks
        candidates = [chunk for chunk in chunks if self._needs_vlm(chunk)]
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
                continue
            progress("vlm", min(88, 78 + int(index / max(len(pending), 1) * 10)), f"VLM 正在补充第 {index}/{len(pending)} 个信息不足片段")
            try:
                result = self.vlm.analyze(selected, chunk.get("asr_text", ""), chunk.get("ocr_text", ""))
            except Exception:
                chunk["vlm_status"] = "failed"
                progress("vlm", 88, "VLM 暂不可用，已降级为 ASR/OCR 结果")
                break
            actions = result.get("actions") if isinstance(result.get("actions"), list) else []
            action_text = "；".join(
                "，".join(str(item.get(key, "")).strip() for key in ("action", "object", "result") if str(item.get(key, "")).strip())
                for item in actions if isinstance(item, dict)
            )
            parts = [str(result.get(key, "")).strip() for key in ("visual_summary", "page", "conflict")]
            chunk["vlm_text"] = "；".join(part for part in [*parts, action_text] if part)
            chunk["vlm"] = result
            chunk["vlm_status"] = "used"
            chunk["vlm_frame_times"] = [seconds for seconds, _ in selected]
            chunk["text"] = " ".join(filter(None, [chunk.get("asr_text"), chunk.get("ocr_text"), chunk.get("vlm_text")]))
        return chunks

    def _enrich(self, title: str, chunks: list[dict]) -> list[dict]:
        if not self.deepseek.enabled:
            for chunk in chunks:
                source = " ".join(filter(None, [chunk.get("asr_text"), chunk.get("ocr_text"), chunk.get("vlm_text")]))
                if source:
                    chunk.update(title=source[:24], summary=source[:100], tags=[])
                else:
                    chunk.update(title="无可识别内容", summary="该片段未检测到语音、画面文字或可用的视觉描述。", tags=[], no_evidence=True)
                chunk["search_text"] = " ".join([chunk["title"], chunk["summary"], chunk.get("asr_text", ""), chunk.get("ocr_text", ""), chunk.get("vlm_text", "")]).strip()
            return chunks
        system = "你是视频内容分析器。根据真实 ASR、OCR 和按需 VLM 视觉证据生成片段标题、摘要和标签。不得虚构。只输出JSON对象。"
        eligible = []
        for chunk in chunks:
            if chunk.get("text", "").strip():
                eligible.append(chunk)
            else:
                chunk.update(title="无可识别内容", summary="该片段未检测到语音、画面文字或可用的视觉描述。", tags=[], no_evidence=True)
        for offset in range(0, len(eligible), 15):
            batch = eligible[offset:offset + 15]
            payload = [{"id": c["id"], "start": c["start"], "end": c["end"], "asr": c["asr_text"], "ocr": c["ocr_text"], "vlm": c.get("vlm_text", "")} for c in batch]
            user = f"视频标题：{title}\n请返回 {{\"segments\":[{{\"id\":...,\"title\":...,\"summary\":...,\"tags\":[...]}}]}}\n数据：{json.dumps(payload, ensure_ascii=False)}"
            try:
                enriched = {item["id"]: item for item in self.deepseek.json(system, user).get("segments", [])}
            except Exception:
                enriched = {}
            for chunk in batch:
                item = enriched.get(chunk["id"], {})
                chunk.update(
                    title=item.get("title") or (chunk["asr_text"] or chunk["ocr_text"] or chunk.get("vlm_text") or "视频片段")[:24],
                    summary=item.get("summary") or (chunk["asr_text"] or chunk["ocr_text"] or chunk.get("vlm_text", ""))[:100],
                    tags=item.get("tags") or [],
                )
        for chunk in chunks:
            chunk["search_text"] = " ".join([
                chunk.get("title", ""), chunk.get("summary", ""),
                " ".join(chunk.get("tags", [])), chunk.get("asr_text", ""), chunk.get("ocr_text", ""), chunk.get("vlm_text", ""),
            ]).strip()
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
                "subtitle": chunk["asr_text"], "ocr_text": chunk["ocr_text"], "vlm_text": chunk.get("vlm_text", ""), "tags": chunk.get("tags", []),
            } for chunk in group]
            chapters.append({
                "id": f"chapter-{len(chapters) + 1}", "title": group[0]["title"],
                "start_time": group[0]["start"], "end_time": group[-1]["end"], "segments": segments,
            })
        summary = "；".join(chunk["summary"] for chunk in chunks[:3]) or f"《{title}》已完成真实 ASR 与 OCR 解析。"
        return {"summary": summary, "tags": tags, "chapters": chapters, "language": language, "asr_count": len(asr), "ocr_count": len(ocr), "vlm_count": sum(1 for chunk in chunks if chunk.get("vlm_status") == "used"), "mode": "real"}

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
        progress("fusion", 78, "正在融合 ASR 与 OCR 时间轴")
        chunks = self._make_chunks(asr, ocr, duration)
        chunks = self._apply_vlm(chunks, frames, video, work, progress)
        progress("semantic", 89, "正在生成语义片段")
        chunks = self._enrich(title, chunks)
        _write_json(work / "chunks.json", chunks)
        analysis = self._analysis(title, language, chunks, asr, ocr)
        _write_json(work / "analysis.json", analysis)
        progress("completed", 100, "真实解析完成")
        # Frames can be regenerated and consume significant space.
        shutil.rmtree(work / "frames", ignore_errors=True)
        shutil.rmtree(work / "vlm_frames", ignore_errors=True)
        return analysis


def semantic_search(question: str, videos: list[dict], analysis_root: Path, deepseek: DeepSeekClient | None = None, top_k: int = 5) -> dict:
    candidates = []
    for video in videos:
        path = analysis_root / video["id"] / "chunks.json"
        if not path.exists():
            continue
        for chunk in json.loads(path.read_text(encoding="utf-8")):
            if chunk.get("no_evidence"):
                continue
            candidates.append({**chunk, "video_id": video["id"], "video_title": video["title"]})
    if not candidates:
        return {"answer": "当前没有可用的真实 ASR/OCR 索引。", "hits": [], "steps": [], "related_questions": []}
    client = deepseek or DeepSeekClient()
    expanded_question = question
    if client.enabled:
        try:
            expansion = client.json(
                "你是中文视频检索查询扩展器。输出JSON对象，不回答问题。",
                f"为查询生成适合检索 ASR 字幕、OCR 画面文字和 VLM 视觉动作描述的关键词、同义词、相关术语。查询：{question}\n返回 {{\"keywords\":[...]}}",
            )
            expanded_question += " " + " ".join(str(word) for word in expansion.get("keywords", [])[:12])
        except Exception:
            pass
    corpus = [_tokens(item.get("search_text") or item["text"]) for item in candidates]
    bm25 = BM25Okapi(corpus)
    scores = np.asarray(bm25.get_scores(_tokens(expanded_question)), dtype=float)
    order = np.argsort(scores)[::-1][:min(12, len(candidates))]
    shortlist = [candidates[int(i)] for i in order]
    result = {}
    if client.enabled:
        prompt_items = [{"id": item["id"], "video_id": item["video_id"], "start": item["start"], "end": item["end"], "text": item["text"]} for item in shortlist]
        try:
            result = client.json(
                "你是视频语义检索器。只依据候选 ASR/OCR/VLM 证据回答，不得虚构。回答正文和步骤中都不要出现时间点或时间范围。输出JSON对象。",
                f"问题：{question}\n候选：{json.dumps(prompt_items, ensure_ascii=False)}\n返回 {{\"answer\":\"不包含时间点的直接回答\",\"ranked_ids\":[...],\"steps\":[\"不包含时间点的步骤\"],\"related_questions\":[三条]}}",
            )
        except Exception:
            result = {}
    ids = result.get("ranked_ids") or [item["id"] for item in shortlist]
    rank = {item_id: i for i, item_id in enumerate(ids)}
    hits = sorted(shortlist, key=lambda item: rank.get(item["id"], 999))[:top_k]
    answer = result.get("answer") or f"找到 {len(hits)} 个相关片段，最相关内容是：{hits[0].get('summary') or hits[0]['text'][:120]}"
    return {"answer": answer, "hits": hits, "steps": result.get("steps") or [item.get("summary", "") for item in hits[:3]], "related_questions": result.get("related_questions") or ["请总结相关片段", "还有哪些相关内容？", "画面文字中提到了什么？"]}
