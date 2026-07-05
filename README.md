# VideoSeek 智能视频检索 Demo

纯本地 FastAPI + SQLite 演示，不调用任何大模型或外部认证 API。视频文件、解析结果、对话历史和导出文件都保存在项目的 `data/` 目录。

## 启动

```bash
cd /Users/suojianguo/Project/VideoSeek
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

浏览器访问 <http://127.0.0.1:8000>，也可在 <http://127.0.0.1:8000/docs> 查看和调试全部 API。

## 快速体验

1. 在“视频库”点击“上传视频”，选择 MP4/MOV/WebM/AVI/MKV 文件。
2. 上传后卡片显示“解析中”，约 3 秒后自动变为“已解析”。
3. 打开解析结果，可切换片段摘要、字幕和章节；输入关键词会立即高亮检索结果。
4. 点击片段会让播放器跳到对应时间；底部可真实导出字幕和剪辑。
5. 返回“对话检索”直接提问。回答会附带可点击片段和 3 条相关追问。

若系统已安装 `ffmpeg`，剪辑导出会执行真实裁剪；未安装时自动退化为可下载的 Demo 文件。

## 主要文件

- `index.html`：保持原黄白视觉语言的 SPA 页面结构
- `app.js`：全部前端交互与接口联调逻辑
- `main.py`：FastAPI、SQLite、Mock 解析/问答及导出接口
- `requirements.txt`：最小运行依赖
