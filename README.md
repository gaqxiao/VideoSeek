# VideoSeek 智能视频检索 Demo

FastAPI + SQLite 视频智能检索 Demo。ASR 使用本地 faster-whisper，OCR 使用本地 RapidOCR；仅当 ASR/OCR 信息不足时，调用 VLM 补充关键帧中的动作、对象和结果；DeepSeek API 负责多模态结果的语义分段、摘要和问答。视频、原始识别结果、索引、对话与导出文件都保存在 `data/`。

## 启动

```bash
cd /Users/suojianguo/Project/VideoSeek
conda activate videoseek
python -m pip install -r requirements.txt
cp .env.example .env
# 编辑 .env，填写 DEEPSEEK_V3_API_KEY；VLM 默认复用同一个 TokenHub Key
python -m uvicorn main:app --reload
```

浏览器访问 <http://127.0.0.1:8000>，也可在 <http://127.0.0.1:8000/docs> 查看和调试全部 API。

## 快速体验

1. 在“视频库”点击“上传视频”，选择 MP4/MOV/WebM/AVI/MKV 文件。
2. 上传后依次执行音频提取、真实 ASR、视频抽帧 OCR、信息充分性判断、按需 VLM 和 DeepSeek 语义处理；视频越长耗时越久。
3. 打开解析结果，可切换片段摘要、字幕和章节；输入关键词会立即高亮检索结果。
4. 点击片段会让播放器跳到对应时间；底部可真实导出字幕和剪辑。
5. 返回“对话检索”直接提问。系统先用 BM25 召回 ASR/OCR/VLM 融合片段，再由 DeepSeek 做语义排序和基于证据的结构化回答。

## 条件式 VLM

- 默认模型：TokenHub `qwen3.5-plus`，通过 OpenAI 兼容接口发送本地关键帧的 Base64 数据。
- 触发条件：ASR 过短，OCR 过少，或无法同时确认动作与结果。
- 关键帧：纯视觉片段按 8 秒切分，仅对待分析片段每 2 秒定向抽帧；过滤黑屏/近似纯色帧并使用感知哈希去重，每个片段最多发送 3 帧。
- 成本保护：每个视频最多分析 6 个信息不足片段，可通过 `VLM_MAX_SEGMENTS` 调整，设置为 `0` 可关闭。
- 独立密钥：设置 `VLM_API_KEY`；留空时复用 `DEEPSEEK_V3_API_KEY`。

首次解析时 faster-whisper 会下载本地模型。默认 `small + CPU int8`；可在 `.env` 调整 `WHISPER_MODEL` 和 OCR 抽帧间隔。

若系统已安装 `ffmpeg`，剪辑导出会执行真实裁剪；未安装时自动退化为可下载的 Demo 文件。

## 主要文件

- `index.html`：保持原黄白视觉语言的 SPA 页面结构
- `app.js`：全部前端交互与接口联调逻辑
- `main.py`：FastAPI、SQLite、任务状态及导出接口
- `ai_pipeline.py`：真实 ASR、OCR、条件式 VLM、时间轴融合、DeepSeek 分段和混合语义检索
- `ocr_worker.py`：隔离运行的 RapidOCR 子进程与重复画面文字过滤
- `vlm_worker.py`：带强制总超时的远程 VLM 隔离子进程
- `requirements.txt`：最小运行依赖
