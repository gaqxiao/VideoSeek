from __future__ import annotations

import json
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from ai_pipeline import DeepSeekClient, RealVideoAnalyzer, semantic_search

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")
DATA = BASE / "data"
UPLOADS = DATA / "uploads"
EXPORTS = DATA / "exports"
THUMBNAILS = DATA / "thumbnails"
ANALYSIS = DATA / "analysis"
DB = DATA / "videoseek.db"
for folder in (DATA, UPLOADS, EXPORTS, THUMBNAILS, ANALYSIS):
    folder.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VideoSeek Local Demo", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn


def probe_duration(path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not path.exists():
        return 0
    try:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=15, check=True,
        )
        return round(float(result.stdout.strip()), 3)
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def generate_thumbnail(video_id: str, source: Path, duration: float = 0) -> Path | None:
    """Extract a real frame for library cards; safe to call repeatedly."""
    target = THUMBNAILS / f"{video_id}.jpg"
    if target.exists() and target.stat().st_size > 0:
        return target
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not source.exists():
        return None
    seek_time = min(30.0, max(1.0, duration * 0.05)) if duration else 1.0
    try:
        result = subprocess.run(
            [ffmpeg, "-y", "-ss", str(seek_time), "-i", str(source), "-frames:v", "1", "-vf", "scale=640:-2", "-q:v", "3", str(target)],
            capture_output=True, timeout=30,
        )
        if result.returncode == 0 and target.exists() and target.stat().st_size > 0:
            return target
    except (OSError, subprocess.SubprocessError):
        pass
    target.unlink(missing_ok=True)
    return None


def init_db() -> None:
    with db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS videos (
              id TEXT PRIMARY KEY, title TEXT NOT NULL, original_name TEXT NOT NULL,
              stored_name TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL,
              parsed_at TEXT, analysis TEXT, duration REAL NOT NULL DEFAULT 0,
              session_id TEXT, analysis_stage TEXT NOT NULL DEFAULT 'queued',
              analysis_progress INTEGER NOT NULL DEFAULT 0, status_info TEXT,
              analysis_error TEXT, analysis_mode TEXT NOT NULL DEFAULT 'mock'
            );
            CREATE TABLE IF NOT EXISTS sessions (
              id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
              id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
              role TEXT NOT NULL, content TEXT NOT NULL, metadata TEXT,
              created_at TEXT NOT NULL, FOREIGN KEY(session_id) REFERENCES sessions(id)
            );
            """
        )
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(videos)")}
        if "duration" not in columns:
            conn.execute("ALTER TABLE videos ADD COLUMN duration REAL NOT NULL DEFAULT 0")
        if "session_id" not in columns:
            conn.execute("ALTER TABLE videos ADD COLUMN session_id TEXT")
        migrations = {
            "analysis_stage": "TEXT NOT NULL DEFAULT 'queued'",
            "analysis_progress": "INTEGER NOT NULL DEFAULT 0",
            "status_info": "TEXT",
            "analysis_error": "TEXT",
            "analysis_mode": "TEXT NOT NULL DEFAULT 'mock'",
        }
        for column, definition in migrations.items():
            if column not in columns:
                conn.execute(f"ALTER TABLE videos ADD COLUMN {column} {definition}")
        for row in conn.execute("SELECT id,stored_name,duration FROM videos").fetchall():
            duration = row["duration"] or probe_duration(UPLOADS / row["stored_name"])
            if duration:
                conn.execute("UPDATE videos SET duration=? WHERE id=?", (duration, row["id"]))
            generate_thumbnail(row["id"], UPLOADS / row["stored_name"], duration)


init_db()
app.mount("/media", StaticFiles(directory=UPLOADS), name="media")
app.mount("/downloads", StaticFiles(directory=EXPORTS), name="downloads")
app.mount("/thumbnails", StaticFiles(directory=THUMBNAILS), name="thumbnails")


def mock_analysis(title: str) -> dict:
    importing = "导入" in title or "import" in title.lower()
    if importing:
        summary = "本视频完整演示了从素材准备、格式校验到批量导入项目的工作流，并重点说明编码兼容、字段映射和导入失败排查方法。"
        tags = ["素材导入", "格式转换", "项目管理", "故障排查", "批量处理"]
        chapters = [
            {"id": "c1", "title": "导入前的素材准备", "start_time": 0, "end_time": 74, "segments": [
                {"id": "s1", "title": "支持的媒体格式", "summary": "介绍 MP4、MOV 与常用音视频编码的兼容范围。", "start_time": 8, "end_time": 34, "subtitle": "在开始导入之前，请先确认素材为 MP4 或 MOV。我们推荐 H.264 视频编码和 AAC 音频编码，这能避免大多数兼容性问题。"},
                {"id": "s2", "title": "文件与目录规范", "summary": "通过统一命名与目录结构提高批量导入效率。", "start_time": 35, "end_time": 74, "subtitle": "批量素材最好按项目和日期建立目录，并在文件名中保留镜次编号。中文文件名可以使用，但不要包含特殊符号。"},
            ]},
            {"id": "c2", "title": "创建项目并批量导入", "start_time": 75, "end_time": 185, "segments": [
                {"id": "s3", "title": "创建目标项目", "summary": "新建项目、选择模板并设置素材存储位置。", "start_time": 82, "end_time": 121, "subtitle": "点击左侧的全局添加按钮，选择新项目模板，填写项目名称与所属部门，然后设置素材保存位置。"},
                {"id": "s4", "title": "拖拽批量导入", "summary": "将多个文件拖入上传区并检查导入队列。", "start_time": 122, "end_time": 185, "subtitle": "现在把准备好的文件拖到黄色上传区域。系统会先做格式校验，绿色对勾表示可以导入，黄色提示则需要确认字段。"},
            ]},
            {"id": "c3", "title": "字段映射与异常排查", "start_time": 186, "end_time": 298, "segments": [
                {"id": "s5", "title": "元数据字段映射", "summary": "把文件名、拍摄日期和自定义标签映射到项目字段。", "start_time": 194, "end_time": 238, "subtitle": "在字段映射页面，将文件名对应素材标题，将目录名映射到项目分类。你还可以统一追加导入批次标签。"},
                {"id": "s6", "title": "解决导入失败", "summary": "针对编码、文件损坏和权限问题给出逐项检查方法。", "start_time": 239, "end_time": 298, "subtitle": "如果导入失败，先查看错误详情。编码不支持时转为 H.264；文件损坏时重新复制源文件；权限错误则更换可写目录。"},
            ]},
        ]
    else:
        summary = f"视频围绕核心概念、实际操作和常见问题展开，并给出了清晰的分步演示。"
        tags = ["操作演示", "知识讲解", "最佳实践", "视频教程"]
        chapters = [
            {"id": "c1", "title": "背景与核心概念", "start_time": 0, "end_time": 68, "segments": [
                {"id": "s1", "title": "主题背景介绍", "summary": "讲解本期内容的目标与应用场景。", "start_time": 6, "end_time": 31, "subtitle": "欢迎来到本期演示，我们会先理解问题背景，再完成一次完整的操作流程。"},
                {"id": "s2", "title": "关键概念说明", "summary": "梳理后续实践所需的核心概念。", "start_time": 32, "end_time": 68, "subtitle": "这里有三个关键点：准备数据、选择合适的配置，以及在执行后检查最终结果。"},
            ]},
            {"id": "c2", "title": "完整操作演示", "start_time": 69, "end_time": 176, "segments": [
                {"id": "s3", "title": "初始化第一个项目", "summary": "演示如何创建项目并完成基础配置。", "start_time": 76, "end_time": 124, "subtitle": "点击黄色的新建按钮，输入项目名称，选择默认模板，然后保存配置，我们的第一个项目就创建好了。"},
                {"id": "s4", "title": "执行与结果验证", "summary": "运行任务并通过状态面板验证处理结果。", "start_time": 125, "end_time": 176, "subtitle": "任务开始后可以在状态面板查看进度。完成标志出现后，打开结果页检查内容是否符合预期。"},
            ]},
            {"id": "c3", "title": "问题排查与总结", "start_time": 177, "end_time": 246, "segments": [
                {"id": "s5", "title": "常见问题与优化建议", "summary": "总结配置错误、性能问题及改进方法。", "start_time": 184, "end_time": 232, "subtitle": "遇到问题时先检查输入格式和权限，再查看日志中的第一条错误。批量处理可以显著提升效率。"},
                {"id": "s6", "title": "课程总结", "summary": "回顾本视频的主要步骤和下一步建议。", "start_time": 233, "end_time": 246, "subtitle": "最后回顾一下：先准备，再配置，然后执行和验证。你现在可以用自己的素材练习一次。"},
            ]},
        ]
    return {"summary": summary, "tags": tags, "chapters": chapters}


def finish_stale_analyses() -> None:
    """Real jobs are long-running; polling must never replace them with Mock data."""


_analyzer = RealVideoAnalyzer(ANALYSIS)
_analysis_lock = threading.Lock()
_cancelled_analyses: set[str] = set()
_cancelled_lock = threading.Lock()


class AnalysisCancelled(Exception):
    """Raised at the next pipeline checkpoint after a parsing video is deleted."""


def _is_analysis_cancelled(video_id: str) -> bool:
    with _cancelled_lock:
        return video_id in _cancelled_analyses


def _analysis_progress(video_id: str, stage: str, progress: int, info: str | None) -> None:
    if _is_analysis_cancelled(video_id):
        raise AnalysisCancelled("视频已被删除，解析任务已取消")
    with db() as conn:
        cursor = conn.execute(
            "UPDATE videos SET analysis_stage=?,analysis_progress=?,status_info=? WHERE id=?",
            (stage, max(0, min(100, progress)), info, video_id),
        )
        if cursor.rowcount == 0:
            raise AnalysisCancelled("视频记录已不存在，解析任务已取消")


def finish_analysis(video_id: str, title: str, stored_path: str, duration: float) -> None:
    try:
        with _analysis_lock:
            analysis = _analyzer.analyze(
                video_id, title, Path(stored_path), duration,
                lambda stage, progress, info=None: _analysis_progress(video_id, stage, progress, info),
            )
        with db() as conn:
            conn.execute(
                "UPDATE videos SET status='parsed',parsed_at=?,analysis=?,analysis_stage='completed',analysis_progress=100,status_info='真实 ASR/OCR 解析完成',analysis_error=NULL,analysis_mode='real' WHERE id=?",
                (now(), json.dumps(analysis, ensure_ascii=False), video_id),
            )
    except AnalysisCancelled:
        shutil.rmtree(ANALYSIS / video_id, ignore_errors=True)
    except Exception as exc:
        with db() as conn:
            conn.execute(
                "UPDATE videos SET status='error',analysis_stage='error',status_info='解析失败',analysis_error=? WHERE id=?",
                (str(exc)[:1000], video_id),
            )
    finally:
        with _cancelled_lock:
            _cancelled_analyses.discard(video_id)


@app.on_event("startup")
def resume_interrupted_analyses() -> None:
    """Resume unfinished local jobs after a single-worker server restart."""
    with db() as conn:
        rows = conn.execute("SELECT id,title,stored_name,duration FROM videos WHERE status='parsing'").fetchall()
    for row in rows:
        threading.Thread(
            target=finish_analysis,
            args=(row["id"], row["title"], str(UPLOADS / row["stored_name"]), row["duration"]),
            daemon=True,
        ).start()


def video_dict(row: sqlite3.Row, include_analysis: bool = False) -> dict:
    item = dict(row)
    item["url"] = f"/media/{item.pop('stored_name')}"
    thumbnail = THUMBNAILS / f"{item['id']}.jpg"
    item["thumbnail_url"] = f"/thumbnails/{thumbnail.name}" if thumbnail.exists() else None
    item.pop("original_name", None)
    raw = item.pop("analysis", None)
    if include_analysis:
        item["analysis"] = json.loads(raw) if raw else None
    elif raw:
        parsed = json.loads(raw)
        item["tags"] = parsed.get("tags", [])
    else:
        item["tags"] = []
    return item


@app.get("/")
def index():
    return FileResponse(BASE / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/app.js")
def javascript():
    return FileResponse(BASE / "app.js", media_type="application/javascript", headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "mode": "real-asr-ocr-vlm",
        "deepseek_configured": _analyzer.deepseek.enabled,
        "vlm_configured": _analyzer.vlm.enabled,
        "vlm_model": _analyzer.vlm.model if _analyzer.vlm.enabled else None,
    }


@app.post("/api/videos", status_code=201)
async def upload_video(background_tasks: BackgroundTasks, file: UploadFile = File(...), title: str | None = Form(None), session_id: str | None = Form(None)):
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"}:
        raise HTTPException(400, "仅支持常见视频文件")
    video_id = uuid.uuid4().hex
    safe_name = f"{video_id}{suffix}"
    stored_path = UPLOADS / safe_name
    with stored_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    display_title = (title or Path(file.filename or "未命名视频").stem).strip()[:120]
    duration = probe_duration(stored_path)
    generate_thumbnail(video_id, stored_path, duration)
    with db() as conn:
        if session_id and not conn.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone():
            stored_path.unlink(missing_ok=True)
            (THUMBNAILS / f"{video_id}.jpg").unlink(missing_ok=True)
            raise HTTPException(404, "当前对话不存在")
        conn.execute(
            "INSERT INTO videos(id,title,original_name,stored_name,status,created_at,parsed_at,analysis,duration,session_id,analysis_stage,analysis_progress,status_info,analysis_error,analysis_mode) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (video_id, display_title, file.filename or safe_name, safe_name, "parsing", now(), None, None, duration, session_id, "queued", 1, "等待真实解析", None, "real"),
        )
    background_tasks.add_task(finish_analysis, video_id, display_title, str(stored_path), duration)
    with db() as conn:
        return video_dict(conn.execute("SELECT * FROM videos WHERE id=?", (video_id,)).fetchone())


@app.get("/api/videos")
def list_videos(status: str = "all", q: str = "", session_id: str | None = None):
    finish_stale_analyses()
    sql, args = "SELECT * FROM videos WHERE 1=1", []
    if status in {"parsed", "parsing"}:
        sql += " AND status=?"; args.append(status)
    if q:
        sql += " AND (title LIKE ? OR analysis LIKE ?)"; args += [f"%{q}%", f"%{q}%"]
    if session_id:
        sql += " AND session_id=?"; args.append(session_id)
    sql += " ORDER BY created_at DESC"
    with db() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [video_dict(r) for r in rows]


@app.get("/api/videos/{video_id}")
def get_video(video_id: str):
    finish_stale_analyses()
    with db() as conn:
        row = conn.execute("SELECT * FROM videos WHERE id=?", (video_id,)).fetchone()
    if not row:
        raise HTTPException(404, "视频不存在")
    return video_dict(row, True)


@app.get("/api/videos/{video_id}/analysis-status")
def analysis_status(video_id: str):
    with db() as conn:
        row = conn.execute("SELECT status,analysis_stage,analysis_progress,status_info,analysis_error,analysis_mode FROM videos WHERE id=?", (video_id,)).fetchone()
    if not row:
        raise HTTPException(404, "视频不存在")
    return dict(row)


@app.post("/api/videos/{video_id}/reanalyze", status_code=202)
def reanalyze_video(video_id: str, background_tasks: BackgroundTasks):
    with db() as conn:
        row = conn.execute("SELECT id,title,stored_name,duration FROM videos WHERE id=?", (video_id,)).fetchone()
        if not row:
            raise HTTPException(404, "视频不存在")
        conn.execute("UPDATE videos SET status='parsing',analysis_stage='queued',analysis_progress=1,status_info='等待真实解析',analysis_error=NULL,analysis_mode='real' WHERE id=?", (video_id,))
    background_tasks.add_task(finish_analysis, row["id"], row["title"], str(UPLOADS / row["stored_name"]), row["duration"])
    return {"video_id": video_id, "status": "parsing"}


@app.delete("/api/videos/{video_id}", status_code=204)
def delete_video(video_id: str):
    with db() as conn:
        row = conn.execute("SELECT stored_name,status FROM videos WHERE id=?", (video_id,)).fetchone()
        if not row: raise HTTPException(404, "视频不存在")
        if row["status"] == "parsing":
            with _cancelled_lock:
                _cancelled_analyses.add(video_id)
        conn.execute("DELETE FROM videos WHERE id=?", (video_id,))
    (UPLOADS / row["stored_name"]).unlink(missing_ok=True)
    (THUMBNAILS / f"{video_id}.jpg").unlink(missing_ok=True)
    shutil.rmtree(ANALYSIS / video_id, ignore_errors=True)


class ClipRequest(BaseModel):
    video_id: str
    start_time: float = Field(ge=0)
    end_time: float = Field(gt=0)
    format: Literal["mp4", "mov", "gif"] = "mp4"
    filename: str | None = Field(default=None, max_length=120)


@app.post("/api/exports/clip")
def export_clip(req: ClipRequest):
    if req.end_time <= req.start_time: raise HTTPException(400, "结束时间必须晚于开始时间")
    with db() as conn:
        row = conn.execute("SELECT * FROM videos WHERE id=?", (req.video_id,)).fetchone()
    if not row: raise HTTPException(404, "视频不存在")
    requested_name = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", (req.filename or "").strip()).strip("_")
    base_name = requested_name or f"{req.video_id}_{int(req.start_time)}-{int(req.end_time)}"
    target = EXPORTS / f"{base_name}.{req.format}"
    source = UPLOADS / row["stored_name"]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-y", "-ss", str(req.start_time), "-t", str(req.end_time - req.start_time), "-i", str(source)]
        cmd += ["-vf", "fps=10,scale=640:-1:flags=lanczos", str(target)] if req.format == "gif" else ["-c", "copy", str(target)]
        result = subprocess.run(cmd, capture_output=True, timeout=90)
        if result.returncode != 0: shutil.copyfile(source, target)
    elif req.format in {"mp4", "mov"}:
        shutil.copyfile(source, target)
    else:
        target.write_bytes(b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;")
    return {"download_url": f"/downloads/{target.name}", "filename": target.name, "simulated": not bool(ffmpeg)}


class SubtitleRequest(BaseModel):
    video_id: str
    range: Literal["all", "segment"] = "all"
    segment_id: str | None = None
    format: Literal["srt", "vtt", "txt", "json"] = "srt"


def stamp(seconds: float, vtt: bool = False) -> str:
    ms = int(seconds * 1000); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02}{'.' if vtt else ','}{ms:03}"


def subtitle_content(req: SubtitleRequest) -> tuple[str, str]:
    with db() as conn:
        row = conn.execute("SELECT title,analysis,status FROM videos WHERE id=?", (req.video_id,)).fetchone()
    if not row: raise HTTPException(404, "视频不存在")
    if row["status"] != "parsed": raise HTTPException(409, "视频仍在解析中")
    segments = [s for c in json.loads(row["analysis"])["chapters"] for s in c["segments"]]
    if req.range == "segment":
        segments = [s for s in segments if s["id"] == req.segment_id]
        if not segments: raise HTTPException(400, "请选择有效片段")
    if req.format == "json":
        content = json.dumps([
            {"index": i, "start_time": s["start_time"], "end_time": s["end_time"], "text": s["subtitle"]}
            for i, s in enumerate(segments, 1)
        ], ensure_ascii=False, indent=2)
    elif req.format == "txt": content = "\n".join(s["subtitle"] for s in segments)
    else:
        blocks = []
        for i, s in enumerate(segments, 1):
            cue = f"{stamp(s['start_time'], req.format == 'vtt')} --> {stamp(s['end_time'], req.format == 'vtt')}"
            blocks.append(f"{i}\n{cue}\n{s['subtitle']}")
        content = ("WEBVTT\n\n" if req.format == "vtt" else "") + "\n\n".join(blocks) + "\n"
    return content, re.sub(r"[^\w\u4e00-\u9fff-]+", "_", row["title"])


@app.post("/api/exports/subtitles/preview")
def preview_subtitles(req: SubtitleRequest):
    content, _ = subtitle_content(req)
    return {"content": content}


@app.post("/api/exports/subtitles")
def export_subtitles(req: SubtitleRequest):
    content, title = subtitle_content(req)
    target = EXPORTS / f"{title}_{req.range}.{req.format}"
    target.write_text(content, encoding="utf-8-sig" if req.format == "txt" else "utf-8")
    return {"download_url": f"/downloads/{target.name}", "filename": target.name}


class SessionCreate(BaseModel):
    title: str = "新对话"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    video_ids: list[str] = Field(default_factory=list)


def session_payload(row: sqlite3.Row) -> dict:
    with db() as conn:
        messages = conn.execute("SELECT role,content,metadata,created_at FROM messages WHERE session_id=? ORDER BY id", (row["id"],)).fetchall()
    item = dict(row)
    item["messages"] = [{**dict(m), "metadata": json.loads(m["metadata"] or "{}") } for m in messages]
    return item


@app.post("/api/sessions", status_code=201)
def create_session(req: SessionCreate):
    sid, ts = uuid.uuid4().hex, now()
    with db() as conn:
        conn.execute("INSERT INTO sessions VALUES (?,?,?,?)", (sid, req.title[:80] or "新对话", ts, ts))
        row = conn.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
    return session_payload(row)


@app.get("/api/sessions")
def list_sessions():
    with db() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM sessions ORDER BY updated_at DESC").fetchall()]


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    with db() as conn: row = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
    if not row: raise HTTPException(404, "对话不存在")
    return session_payload(row)


@app.delete("/api/sessions/{session_id}", status_code=204)
def delete_session(session_id: str):
    with db() as conn:
        if not conn.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone(): raise HTTPException(404, "对话不存在")
        conn.execute("UPDATE videos SET session_id=NULL WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))


@app.post("/api/sessions/{session_id}/ask")
def ask(session_id: str, req: AskRequest):
    with db() as conn:
        session = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if not session: raise HTTPException(404, "对话不存在")
        query = "SELECT * FROM videos WHERE status='parsed'"
        args: list[str] = []
        if req.video_ids:
            query += f" AND id IN ({','.join('?' for _ in req.video_ids)})"; args = req.video_ids
        videos = conn.execute(query + " ORDER BY parsed_at DESC", args).fetchall()
    real_result = semantic_search(req.question, [dict(video) for video in videos], ANALYSIS, _analyzer.deepseek)
    real_hits = real_result["hits"]
    if real_hits:
        video_urls = {video["id"]: f"/media/{video['stored_name']}" for video in videos}
        answer = real_result["answer"]
        steps = [step for step in real_result["steps"] if step]
        clips = [{
            "video_id": hit["video_id"],
            "video_url": video_urls.get(hit["video_id"], ""),
            "thumbnail_url": f"/thumbnails/{hit['video_id']}.jpg",
            "start_time": hit["start"], "end_time": hit["end"],
        } for hit in real_hits]
        related = real_result["related_questions"][:3]
        metadata = {"clips": clips, "steps": steps, "related_questions": related, "retrieval_mode": "real-semantic"}
    else:
        # Compatibility fallback for legacy Mock videos that have not been re-analyzed.
        keywords = [x for x in re.findall(r"[\w\u4e00-\u9fff]+", req.question.lower()) if len(x) > 1]
        keywords += [term for term in ("创建", "项目", "导入", "格式", "性能", "优化", "问题", "配置") if term in req.question]
        scored = []
        for v in videos:
            analysis = json.loads(v["analysis"])
            for chapter in analysis["chapters"]:
                for seg in chapter["segments"]:
                    text = f"{seg['title']} {seg['summary']} {seg['subtitle']}".lower()
                    scored.append((sum(1 for key in keywords if key in text), v, seg))
        scored.sort(key=lambda item: item[0], reverse=True)
        hits = scored[:3] if scored else []
        if hits:
            best = hits[0][2]
            steps = [segment["summary"] for _, _, segment in hits]
            answer = f"在视频中，讲师从「{best['title']}」开始详细说明。{best['summary']}"
        else:
            steps, answer = [], "当前还没有可检索的视频，请先上传并完成真实解析。"
        clips = [{"video_id": v["id"], "video_url": f"/media/{v['stored_name']}", "thumbnail_url": f"/thumbnails/{v['id']}.jpg", "start_time": segment["start_time"], "end_time": segment["end_time"]} for _, v, segment in hits]
        related = ["请总结相关片段", "还有哪些相关内容？", "画面文字中提到了什么？"]
        metadata = {"clips": clips, "steps": steps, "related_questions": related, "retrieval_mode": "legacy-mock"}
    ts = now()
    with db() as conn:
        conn.execute("INSERT INTO messages(session_id,role,content,metadata,created_at) VALUES (?,?,?,?,?)", (session_id, "user", req.question, "{}", ts))
        conn.execute("INSERT INTO messages(session_id,role,content,metadata,created_at) VALUES (?,?,?,?,?)", (session_id, "assistant", answer, json.dumps(metadata, ensure_ascii=False), ts))
        count = conn.execute("SELECT COUNT(*) FROM messages WHERE session_id=?", (session_id,)).fetchone()[0]
        if count <= 2:
            conn.execute("UPDATE sessions SET title=?,updated_at=? WHERE id=?", (req.question[:32], ts, session_id))
        else: conn.execute("UPDATE sessions SET updated_at=? WHERE id=?", (ts, session_id))
    return {"answer": answer, **metadata}


def _stream_event(event: dict) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


@app.post("/api/sessions/{session_id}/ask/stream")
def ask_stream(session_id: str, req: AskRequest):
    """Stream retrieval state, answer text and final evidence as NDJSON."""
    def generate():
        yield _stream_event({"type": "status"})
        try:
            result = ask(session_id, req)
            answer = result.pop("answer")
            yield _stream_event({"type": "start"})
            for offset in range(0, len(answer), 2):
                yield _stream_event({"type": "delta", "content": answer[offset:offset + 2]})
                time.sleep(0.025)
            yield _stream_event({"type": "done", "metadata": result})
        except HTTPException as exc:
            yield _stream_event({"type": "error", "content": str(exc.detail)})
        except Exception as exc:
            yield _stream_event({"type": "error", "content": f"生成回答失败：{str(exc)[:300]}"})

    return StreamingResponse(
        generate(), media_type="application/x-ndjson; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
