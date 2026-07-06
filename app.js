const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
const state = { view: "chat", videos: [], filter: "all", query: "", session: null, sessions: [], video: null, tab: "segments", selectedSegment: null, selectedChapterId: null, poll: null, analyzedExpanded: true, uploadOrigin: "chat", asking: false };

async function api(path, options = {}) {
  const config = { ...options, headers: { ...(options.body instanceof FormData ? {} : { "Content-Type": "application/json" }), ...(options.headers || {}) } };
  const response = await fetch(path, config);
  if (!response.ok) {
    let message = `请求失败 (${response.status})`;
    try { message = (await response.json()).detail || message; } catch (_) {}
    throw new Error(message);
  }
  return response.status === 204 ? null : response.json();
}

function esc(value = "") { const node = document.createElement("div"); node.textContent = value; return node.innerHTML; }
const systemIssuePattern = /(?:OCR|ASR|VLM|语音识别|文字识别).{0,20}(?:不一致|不准确|错误|冲突|重复|缺失|失败|模糊|置信度|识别出|未识别)/i;
function publicSummary(value = "") { return String(value).split(/(?<=[。！？；])\s*/).filter(sentence => sentence && !systemIssuePattern.test(sentence)).join("").trim(); }
function publicTags(tags = []) { return tags.map(tag => String(tag).replace(/^#\s*/, "").trim()).filter((tag, index, all) => tag && !systemIssuePattern.test(tag) && !["ocr", "asr", "vlm", "识别错误", "识别问题"].includes(tag.toLowerCase()) && all.indexOf(tag) === index); }
function formatTime(seconds = 0) { const n = Math.max(0, Math.floor(seconds)); const h = Math.floor(n / 3600); const m = Math.floor((n % 3600) / 60); const s = n % 60; return h ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}` : `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`; }
function parsingProgress(video) { return Math.max(1, Math.min(99, Number(video.analysis_progress) || 1)); }
function libraryStatus(video) { if (video.status === "parsed") return '<span class="thumb-status parsed">● 已解析</span>'; if (video.status === "error") return '<span class="thumb-status error">! 解析失败</span>'; return `<span class="thumb-status parsing" title="${esc(video.status_info || "正在解析")}">◔ 解析中 ${parsingProgress(video)}%</span>`; }
function parseTime(value = "") { const parts = String(value).trim().split(":").map(Number); if (!parts.length || parts.some(Number.isNaN)) return NaN; return parts.reduce((total, part) => total * 60 + part, 0); }
function toast(message) { const el = $("#toast"); el.textContent = message; el.classList.add("show"); setTimeout(() => el.classList.remove("show"), 2400); }
function openModal(id) { $(id).classList.add("open"); }
function closeModals() { $$(".modal-backdrop").forEach(x => x.classList.remove("open")); $("#clip-preview-video")?.pause(); }
function download(url) { const a = document.createElement("a"); a.href = url; a.download = ""; document.body.append(a); a.click(); a.remove(); }
function clipBounds() {
  const duration = state.video?.duration || Infinity;
  const start = Math.max(0, parseTime($("#clip-start").value));
  const end = Math.min(duration, parseTime($("#clip-end").value));
  return { start, end, valid: Number.isFinite(start) && Number.isFinite(end) && end > start };
}
function syncClipPreview(seekToStart = true) {
  const bounds = clipBounds(), preview = $("#clip-preview-video");
  $("#clip-preview-range").textContent = bounds.valid ? `${formatTime(bounds.start)} – ${formatTime(bounds.end)}` : "时间范围无效";
  if (!bounds.valid) return;
  if (seekToStart && preview.readyState) preview.currentTime = bounds.start;
  else if (preview.currentTime < bounds.start || preview.currentTime >= bounds.end) preview.currentTime = bounds.start;
}
function showSelectedFile(file) {
  const drop = $("#upload-drop"), name = $("#upload-file-name");
  drop.classList.toggle("has-file", Boolean(file));
  name.textContent = file ? `${file.name} · ${(file.size / 1024 / 1024).toFixed(1)} MB` : "";
  if (file && !$("#upload-title").value.trim()) $("#upload-title").value = file.name.replace(/\.[^.]+$/, "");
}

function navigate(view) {
  state.view = view;
  $$(".view").forEach(x => x.classList.remove("active"));
  $(`#${view}-view`).classList.add("active");
  $$('[data-nav]').forEach(x => x.classList.toggle("active", x.dataset.nav === view));
  $("#topbar").classList.toggle("library-mode", view === "library");
  $("#page-title").textContent = view === "chat" ? `对话检索${state.session ? `：${state.session.title}` : ""}` : view === "library" ? "视频库管理" : (state.video?.title || "视频深度解析");
  if (view === "library") loadVideos();
}

async function loadSessions(preferredId) {
  state.sessions = await api("/api/sessions");
  if (!state.sessions.length) {
    const created = await api("/api/sessions", { method: "POST", body: JSON.stringify({ title: "新对话" }) });
    state.sessions = [created];
  }
  renderSessions();
  const id = preferredId || state.session?.id || state.sessions[0].id;
  await selectSession(id);
}

function renderSessions() {
  $("#sessions").innerHTML = state.sessions.map(s => `<div role="button" tabindex="0" class="session ${state.session?.id === s.id ? "active" : ""}" data-session="${s.id}"><span>${esc(s.title)}</span><small>${new Date(s.updated_at).toLocaleString("zh-CN", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" })}</small><button class="delete" data-delete-session="${s.id}" title="删除">×</button></div>`).join("");
}

async function selectSession(id) {
  state.session = await api(`/api/sessions/${id}`);
  renderSessions(); renderMessages();
  if (state.view === "chat") $("#page-title").textContent = `对话检索：${state.session.title}`;
}

function assistantHtml(message) {
  const metadata = message.metadata || {};
  if (message.streaming) return `<div class="message"><div class="avatar">AI</div><div class="assistant-body"><div class="bubble streaming-bubble"><span class="streaming-content">${esc(message.content)}</span><span class="typing-cursor"></span><span class="loading-dots" aria-label="AI 正在生成"><i></i><i></i><i></i></span></div></div></div>`;
  const clipItems = metadata.clips || [], steps = metadata.steps || [];
  const clips = clipItems.map(c => `<div class="clip-card" data-clip-video="${c.video_id}" data-time="${c.start_time}"><strong>▶ ${esc(c.title)} · ${formatTime(c.start_time)}–${formatTime(c.end_time)}</strong><small>${esc(c.video_title)}<br>${esc(c.subtitle)}</small></div>`).join("");
  const questions = (metadata.related_questions || []).map(q => `<button class="pill" data-question="${esc(q)}">${esc(q)}</button>`).join("");
  if (steps.length || clipItems.length) {
    const evidence = clipItems[0];
    const evidenceHtml = evidence?.video_url ? `<div class="ai-video-clip"><video class="ai-inline-clip" controls preload="metadata" poster="${esc(evidence.thumbnail_url || "")}" src="${esc(evidence.video_url)}#t=${Number(evidence.start_time) || 0},${Number(evidence.end_time) || 0}" data-start="${Number(evidence.start_time) || 0}" data-end="${Number(evidence.end_time) || 0}"></video></div>` : "";
    const thinkingHtml = steps.length ? `<details class="ai-thinking" open><summary><span class="thinking-chevron">⌄</span><span>思考内容</span><small>点击隐藏</small></summary><div class="thinking-body"><ul class="ai-steps">${steps.map(step => `<li>${esc(step)}</li>`).join("")}</ul></div></details>` : "";
    return `<div class="message"><div class="avatar">AI</div><div class="assistant-body"><div class="ai-structured">${thinkingHtml}<div class="ai-final-answer"><p class="ai-structured-intro">${esc(message.content)}</p>${evidenceHtml}</div></div>${questions ? `<div class="questions">${questions}</div>` : ""}</div></div>`;
  }
  return `<div class="message"><div class="avatar">AI</div><div class="assistant-body"><div class="bubble">${esc(message.content)}</div>${clips}${questions ? `<div class="questions">${questions}</div>` : ""}</div></div>`;
}

function renderMessages() {
  const messages = state.session?.messages || [];
  const parsedVideos = state.videos.filter(v => v.status === "parsed" && v.session_id === state.session?.id);
  const videoCards = parsedVideos.map(v => `<button class="analyzed-video" data-video="${v.id}" title="打开 ${esc(v.title)}"><span class="analyzed-video-icon ${v.thumbnail_url ? "has-cover" : ""}">${v.thumbnail_url ? `<img src="${v.thumbnail_url}" alt="${esc(v.title)} 的视频封面" loading="lazy">` : "▣"}</span><span class="analyzed-video-info"><strong>${esc(v.title)}</strong><small>◷ ${formatTime(v.duration)}</small></span></button>`).join("");
  $("#messages").innerHTML = `<div class="analysis-state ${state.analyzedExpanded ? "" : "collapsed"}"><button class="analysis-state-head" data-toggle-analysis><span class="analysis-state-title"><span class="analysis-chevron">⌄</span>${parsedVideos.length} 个视频已解析</span><span class="good">● 解析完成</span></button><div class="analysis-state-list">${videoCards || '<div class="status">暂无已解析视频</div>'}</div></div>` +
    (messages.length ? messages.map(m => m.role === "user" ? `<div class="message user"><div class="bubble">${esc(m.content)}</div></div>` : assistantHtml(m)).join("") : assistantHtml({ content: "你好，我可以帮你从视频中找到相关内容。你可以问我关于视频内容、具体动作或提到的关键术语。", metadata: { related_questions: ["如何上传并解析视频？", "视频中讲了哪些核心内容？"] } }));
  const box = $("#messages"); box.scrollTop = box.scrollHeight;
  $$(".ai-inline-clip", box).forEach(video => {
    const start = Number(video.dataset.start) || 0, end = Number(video.dataset.end) || Infinity;
    video.addEventListener("loadedmetadata", () => { video.currentTime = start; }, { once: true });
    video.addEventListener("play", () => { if (video.currentTime < start || video.currentTime >= end) video.currentTime = start; });
    video.addEventListener("timeupdate", () => { if (!video.paused && video.currentTime >= end) { video.pause(); video.currentTime = end; } });
  });
}

async function ask(question) {
  question = (question || $("#question").value).trim();
  if (!question || !state.session || state.asking) return;
  state.asking = true; $("#send").disabled = true;
  $("#question").value = "";
  const assistant = { role: "assistant", content: "", metadata: {}, streaming: true };
  state.session.messages.push({ role: "user", content: question, metadata: {} }, assistant);
  renderMessages();
  try {
    const response = await fetch(`/api/sessions/${state.session.id}/ask/stream`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question, video_ids: [] }) });
    if (!response.ok || !response.body) throw new Error(`请求失败 (${response.status})`);
    const reader = response.body.getReader(), decoder = new TextDecoder(); let buffer = "", completed = false;
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const lines = buffer.split("\n"); buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.type === "status") assistant.content = "";
        if (event.type === "start") assistant.content = "";
        if (event.type === "delta") assistant.content += event.content;
        if (event.type === "done") { assistant.metadata = event.metadata || {}; assistant.streaming = false; completed = true; }
        if (event.type === "error") throw new Error(event.content || "生成回答失败");
        const content = $(".streaming-content"); if (content) content.textContent = assistant.content;
        const box = $("#messages"); box.scrollTop = box.scrollHeight;
      }
      if (done) break;
    }
    if (!completed) throw new Error("回答流意外中断");
    await loadSessions(state.session.id);
  } catch (error) { assistant.content = `回答失败：${error.message}`; assistant.streaming = false; toast(error.message); renderMessages(); }
  finally { state.asking = false; $("#send").disabled = false; }
}

async function loadVideos(silent = false) {
  try {
    state.videos = await api("/api/videos");
    renderLibrary(); renderMessages();
    const parsing = state.videos.some(v => v.status === "parsing");
    $("#top-status").innerHTML = parsing ? `<span class="spinner"></span> 视频解析中` : "";
    clearTimeout(state.poll);
    if (parsing) state.poll = setTimeout(() => loadVideos(true), 1200);
  } catch (e) { if (!silent) toast(e.message); }
}

function renderLibrary() {
  const query = state.query.toLowerCase();
  const visible = state.videos.filter(v => (state.filter === "all" || v.status === state.filter) && (!query || `${v.title} ${publicTags(v.tags || []).join(" ")}`.toLowerCase().includes(query)));
  const parsedCount = state.videos.filter(v => v.status === "parsed").length, parsingCount = state.videos.filter(v => v.status === "parsing").length;
  $("#filters [data-filter='all']").textContent = "全部视频"; $("#filters [data-filter='parsed']").textContent = `已解析 (${parsedCount})`; $("#filters [data-filter='parsing']").textContent = `解析中 (${parsingCount})`;
  $("#video-grid").innerHTML = visible.length ? visible.map(v => {
    let primaryAction;
    if (v.status === "error") primaryAction = `<button class="open-video" data-reanalyze="${v.id}" title="${esc(v.analysis_error || "解析失败")}">重新解析</button>`;
    else if (v.status === "parsed") primaryAction = `<button class="open-video" data-video="${v.id}">查看解析结果</button>`;
    else primaryAction = `<button class="open-video" disabled>${esc(v.status_info || "正在解析…")}</button>`;
    return `<article class="video-card"><div class="thumb">${v.thumbnail_url ? `<img src="${v.thumbnail_url}" alt="${esc(v.title)} 的视频封面" loading="lazy">` : '<div class="thumb-fallback"></div>'}<button class="delete-video" data-delete-video="${v.id}" data-video-title="${esc(v.title)}" title="删除视频">⌫ 删除</button>${libraryStatus(v)}${v.duration ? `<span class="thumb-duration">${formatTime(v.duration)}</span>` : ""}</div><div class="video-info"><h3 title="${esc(v.title)}">${esc(v.title)}</h3><div>${publicTags(v.tags || []).slice(0, 3).map(t => `<span class="tag">${esc(t)}</span>`).join("")}</div><div class="video-actions">${primaryAction}</div></div></article>`;
  }).join("") : `<div class="empty">还没有符合条件的视频<br><button class="primary" data-upload style="margin-top:14px">上传第一个视频</button></div>`;
}

async function uploadVideo() {
  const file = $("#upload-file").files[0];
  if (!file) return toast("请先选择一个视频文件");
  const data = new FormData(); data.append("file", file); if ($("#upload-title").value.trim()) data.append("title", $("#upload-title").value.trim());
  if (state.uploadOrigin === "chat" && state.session?.id) data.append("session_id", state.session.id);
  const progress = $("#upload-progress"); progress.innerHTML = '<span class="spinner"></span> 正在上传，请不要关闭窗口…';
  $("#upload-submit").disabled = true;
  try {
    await api("/api/videos", { method: "POST", body: data });
    progress.textContent = "上传完成，后台正在进行真实 ASR/OCR 解析"; toast("上传成功，真实解析已进入队列"); closeModals(); navigate(state.uploadOrigin === "chat" ? "chat" : "library");
    $("#upload-file").value = ""; $("#upload-title").value = ""; showSelectedFile(null); await loadVideos();
  } catch (e) { progress.textContent = e.message; }
  finally { $("#upload-submit").disabled = false; }
}

async function openVideo(id, at = null) {
  try {
    const video = await api(`/api/videos/${id}`);
    if (video.status !== "parsed") return toast("视频还在解析中，请稍候");
    state.video = video; state.selectedSegment = video.analysis.chapters[0]?.segments[0] || null; state.selectedChapterId = video.analysis.chapters[0]?.id || null;
    $("#player").src = video.url; $("#summary").textContent = publicSummary(video.analysis.summary) || "暂无可展示的视频内容摘要。";
    $("#tags").innerHTML = publicTags(video.analysis.tags).map(t => `<span class="related-tag"># ${esc(t)}</span>`).join("");
    navigate("detail"); renderAnalysis();
    if (at !== null) seek(at);
  } catch (e) { toast(e.message); }
}

function allSegments() { return state.video?.analysis?.chapters.flatMap(c => c.segments.map(s => ({ ...s, chapter: c.title }))) || []; }
function highlight(value, query) { if (!query) return esc(value); const safe = query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); return esc(value).replace(new RegExp(`(${safe})`, "gi"), "<mark>$1</mark>"); }
function renderAnalysis() {
  if (!state.video?.analysis) return;
  const q = $("#result-search").value.trim(); let html = "";
  if (state.tab === "chapters") {
    const chapters = state.video.analysis.chapters.filter(c => !q || JSON.stringify(c).toLowerCase().includes(q.toLowerCase()));
    html = chapters.length ? `<div class="chapter-timeline">${chapters.map(c => `<div class="chapter-item ${state.selectedChapterId === c.id ? "active" : ""}" data-chapter="${c.id}" data-time="${c.start_time}"><span class="chapter-node"></span><div class="chapter-copy"><h4>${highlight(c.title, q)}</h4><p>${highlight(c.summary || c.segments[0]?.summary || `${c.segments.length} 个语义片段`, q)}</p>${c.segments?.length ? `<div class="chapter-segments"><span class="chapter-segments-label">包含片段</span>${c.segments.map((s, index) => `<span class="chapter-segment-title">${index + 1}. ${highlight(s.title || `片段 ${index + 1}`, q)}</span>`).join("")}</div>` : ""}</div><div class="chapter-time"><span>${formatTime(c.start_time)}</span><span class="chapter-time-dash">–</span><span>${formatTime(c.end_time)}</span></div></div>`).join("")}</div>` : "";
  } else {
    const segments = allSegments().filter(s => !q || `${s.title} ${s.summary} ${s.subtitle} ${s.ocr_text || ""} ${s.chapter}`.toLowerCase().includes(q.toLowerCase()));
    html = segments.map(s => state.tab === "segments"
      ? `<div class="result-card segment-summary-card" data-segment="${s.id}" data-time="${s.start_time}"><h4>${highlight(s.title, q)}</h4><span class="segment-time">${formatTime(s.start_time)} – ${formatTime(s.end_time)}</span><p>${highlight(s.summary, q)}</p><button class="play-segment" data-time="${s.start_time}" type="button"><span class="play-segment-icon">▶</span>播放此片段</button></div>`
      : `<div class="result-card" data-segment="${s.id}" data-time="${s.start_time}"><h4>▶ ${highlight(s.title, q)}</h4><small>${formatTime(s.start_time)}–${formatTime(s.end_time)} · ${highlight(s.chapter, q)}</small><p>${highlight(s.subtitle || "（无语音字幕）", q)}</p>${s.ocr_text ? `<div class="ocr-evidence">画面文字：${highlight(s.ocr_text, q)}</div>` : ""}</div>`
    ).join("");
  }
  $("#analysis-results").innerHTML = html || `<div class="empty">没有匹配“${esc(q)}”的内容</div>`;
}

function seek(time) { const player = $("#player"); const go = () => { player.currentTime = Number(time); player.play().catch(() => {}); }; player.readyState ? go() : player.addEventListener("loadedmetadata", go, { once: true }); }
function subtitlePayload() { return { video_id: state.video.id, range: $('input[name="subtitle-range"]:checked')?.value || "all", segment_id: state.selectedSegment?.id || null, format: $("[data-subtitle-format].active")?.dataset.subtitleFormat || "srt" }; }
async function previewSubtitles() { if (!state.video) return; $("#subtitle-preview").textContent = "正在生成预览..."; try { $("#subtitle-preview").textContent = (await api("/api/exports/subtitles/preview", { method: "POST", body: JSON.stringify(subtitlePayload()) })).content; } catch (e) { $("#subtitle-preview").textContent = e.message; } }

document.addEventListener("click", async event => {
  if (event.target.closest("[data-toggle-analysis]")) { state.analyzedExpanded = !state.analyzedExpanded; renderMessages(); return; }
  const nav = event.target.closest("[data-nav]"); if (nav) navigate(nav.dataset.nav);
  if (event.target.closest("[data-upload]")) { state.uploadOrigin = state.view === "chat" ? "chat" : "library"; openModal("#upload-modal"); }
  if (event.target.closest("[data-close]")) closeModals();
  const session = event.target.closest("[data-session]"); if (session && !event.target.closest("[data-delete-session]")) { await selectSession(session.dataset.session); navigate("chat"); return; }
  const del = event.target.closest("[data-delete-session]"); if (del) { event.stopPropagation(); if (confirm("删除这个对话及其全部消息？")) { await api(`/api/sessions/${del.dataset.deleteSession}`, { method: "DELETE" }); state.session = null; await loadSessions(); } }
  const deleteVideo = event.target.closest("[data-delete-video]"); if (deleteVideo) { event.stopPropagation(); const title = deleteVideo.dataset.videoTitle || "该视频"; if (confirm(`确定删除“${title}”吗？\n视频源文件、封面和解析结果都会被删除，且无法恢复。`)) { try { await api(`/api/videos/${deleteVideo.dataset.deleteVideo}`, { method: "DELETE" }); if (state.video?.id === deleteVideo.dataset.deleteVideo) state.video = null; toast("视频已删除"); await loadVideos(); } catch (e) { toast(e.message); } } return; }
  const filter = event.target.closest("[data-filter]"); if (filter) { state.filter = filter.dataset.filter; $$("#filters button").forEach(x => x.classList.toggle("active", x === filter)); loadVideos(); }
  const video = event.target.closest("[data-video]"); if (video) openVideo(video.dataset.video);
  const reanalyze = event.target.closest("[data-reanalyze]"); if (reanalyze) { try { await api(`/api/videos/${reanalyze.dataset.reanalyze}/reanalyze`, { method: "POST" }); toast("已重新加入真实解析队列"); loadVideos(); } catch (e) { toast(e.message); } return; }
  const clipVideo = event.target.closest("[data-clip-video]"); if (clipVideo) openVideo(clipVideo.dataset.clipVideo, clipVideo.dataset.time);
  const chapter = event.target.closest("[data-chapter]"); if (chapter) { state.selectedChapterId = chapter.dataset.chapter; seek(chapter.dataset.time); renderAnalysis(); return; }
  const time = event.target.closest("[data-time]"); if (time && !time.dataset.clipVideo) { const seg = time.closest("[data-segment]"); if (seg) state.selectedSegment = allSegments().find(s => s.id === seg.dataset.segment); seek(time.dataset.time); }
  const question = event.target.closest("[data-question]"); if (question) ask(question.dataset.question);
  const tab = event.target.closest("[data-tab]"); if (tab) { state.tab = tab.dataset.tab; $$("[data-tab]").forEach(x => x.classList.toggle("active", x === tab)); renderAnalysis(); }
  const clipFormat = event.target.closest("[data-clip-format]"); if (clipFormat) { $$("[data-clip-format]").forEach(x => x.classList.toggle("active", x === clipFormat)); }
  const subtitleFormat = event.target.closest("[data-subtitle-format]"); if (subtitleFormat) { $$("[data-subtitle-format]").forEach(x => x.classList.toggle("active", x === subtitleFormat)); previewSubtitles(); }
});

$("#new-chat").onclick = async () => { const created = await api("/api/sessions", { method: "POST", body: JSON.stringify({ title: "新对话" }) }); await loadSessions(created.id); navigate("chat"); };
$("#send").onclick = () => ask();
$("#question").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); } });
$("#upload-submit").onclick = uploadVideo;
$("#upload-file").addEventListener("change", e => showSelectedFile(e.target.files[0]));
const uploadDrop = $("#upload-drop");
["dragenter", "dragover"].forEach(type => uploadDrop.addEventListener(type, e => { e.preventDefault(); uploadDrop.classList.add("dragging"); }));
["dragleave", "drop"].forEach(type => uploadDrop.addEventListener(type, e => { e.preventDefault(); uploadDrop.classList.remove("dragging"); }));
uploadDrop.addEventListener("drop", e => { const file = [...e.dataTransfer.files].find(f => f.type.startsWith("video/") || /\.(mp4|mov|m4v|webm|avi|mkv)$/i.test(f.name)); if (!file) return toast("请拖入支持的视频文件"); const transfer = new DataTransfer(); transfer.items.add(file); $("#upload-file").files = transfer.files; showSelectedFile(file); });
$("#library-search").addEventListener("input", e => { clearTimeout(e.target.timer); e.target.timer = setTimeout(() => { state.query = e.target.value.trim(); loadVideos(); }, 250); });
$("#result-search").addEventListener("input", renderAnalysis);
$("#clip-btn").onclick = () => { const s = state.selectedSegment, duration = state.video.duration || 30; let start = Math.max(0, s?.start_time || 0), end = Math.min(duration, s?.end_time || Math.min(30, duration)); if (start >= duration || end <= start) { start = 0; end = Math.min(30, duration); } $("#clip-start").value = formatTime(start); $("#clip-end").value = formatTime(end); const preview = $("#clip-preview-video"); preview.src = state.video.url; preview.poster = state.video.thumbnail_url || ""; preview.addEventListener("loadedmetadata", () => syncClipPreview(true), { once: true }); $("#clip-filename").value = `${state.video.title}_片段_01`; $$("[data-clip-format]").forEach(x => x.classList.toggle("active", x.dataset.clipFormat === "mp4")); syncClipPreview(false); openModal("#clip-modal"); };
$("#clip-submit").onclick = async () => { try { const format = $("[data-clip-format].active")?.dataset.clipFormat || "mp4"; const start = parseTime($("#clip-start").value), end = parseTime($("#clip-end").value); if (!Number.isFinite(start) || !Number.isFinite(end)) throw new Error("请输入正确的时间，例如 08:14"); const result = await api("/api/exports/clip", { method: "POST", body: JSON.stringify({ video_id: state.video.id, start_time: start, end_time: end, format, filename: $("#clip-filename").value.trim() }) }); download(result.download_url); closeModals(); toast(result.simulated ? "Demo 导出文件已生成" : "物理裁剪完成"); } catch (e) { toast(e.message); } };
const clipPreview = $("#clip-preview-video");
$("#clip-start").addEventListener("change", () => syncClipPreview(true)); $("#clip-end").addEventListener("change", () => syncClipPreview(false));
clipPreview.addEventListener("play", () => { const bounds = clipBounds(); if (bounds.valid && (clipPreview.currentTime < bounds.start || clipPreview.currentTime >= bounds.end)) clipPreview.currentTime = bounds.start; });
clipPreview.addEventListener("timeupdate", () => { const bounds = clipBounds(); if (bounds.valid && !clipPreview.paused && clipPreview.currentTime >= bounds.end) { clipPreview.pause(); clipPreview.currentTime = bounds.end; } });
$("#subtitle-btn").onclick = () => { $$("[data-subtitle-format]").forEach(x => x.classList.toggle("active", x.dataset.subtitleFormat === "srt")); $('input[name="subtitle-range"][value="all"]').checked = true; openModal("#subtitle-modal"); previewSubtitles(); };
$$('input[name="subtitle-range"]').forEach(x => x.addEventListener("change", previewSubtitles));
$("#subtitle-download").onclick = async () => { try { const result = await api("/api/exports/subtitles", { method: "POST", body: JSON.stringify(subtitlePayload()) }); download(result.download_url); closeModals(); toast("字幕文件已生成"); } catch (e) { toast(e.message); } };
$$(".modal-backdrop").forEach(x => x.addEventListener("click", e => { if (e.target === x) closeModals(); }));

(async function init() {
  try { await loadVideos(true); await loadSessions(); }
  catch (e) { $("#messages").innerHTML = `<div class="empty">后端连接失败：${esc(e.message)}<br>请使用 uvicorn main:app --reload 启动服务</div>`; }
})();
