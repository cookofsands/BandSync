import React, { useEffect, useMemo, useRef, useState } from "react";
import { api } from "./api";
import { MetricCards } from "./components/MetricCards";
import { ProblemTimeline } from "./components/ProblemTimeline";
import { TempoChart } from "./components/TempoChart";
import { UploadPanel } from "./components/UploadPanel";
import type {
  AnalysisResult,
  Health,
  ProblemWindow,
  RehearsalSession,
  Report,
  ReportStructured,
  Track,
} from "./types";

const POLL_INTERVAL_MS = 1_500;
const MAX_POLL_ATTEMPTS = 800;
const delay = (milliseconds: number) =>
  new Promise((resolve) => window.setTimeout(resolve, milliseconds));

/** Instruments surfaced by HTDemucs4_6stems separation (in canonical order). */
const SEPARATED_INSTRUMENTS: ReadonlyArray<string> = [
  "drums",
  "bass",
  "vocals",
  "guitar",
  "piano",
  "other",
];

const INSTRUMENT_LABEL: Record<string, string> = {
  drums: "鼓",
  bass: "贝斯",
  guitar: "吉他",
  vocals: "人声",
  piano: "钢琴",
  other: "其他",
  mix: "混音",
};

function downloadText(filename: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

function renderRatingBadge(rating: number | undefined | null): React.ReactElement | null {
  if (rating == null || Number.isNaN(rating)) return null;
  let tone: "good" | "mid" | "bad" = "mid";
  if (rating >= 80) tone = "good";
  else if (rating < 60) tone = "bad";
  return (
    <span className={`rating-badge rating-badge--${tone}`}>
      {Math.round(rating)}
      <small>/100</small>
    </span>
  );
}

function StructuredReportView({ structured }: { structured: ReportStructured }) {
  return (
    <div className="structured-report">
      <div className="structured-report__header">
        {renderRatingBadge(structured.overall_rating)}
        {structured.worth_rehearing === false ? (
          <span className="tag tag--warn">仍值得复练</span>
        ) : structured.worth_rehearing === true ? (
          <span className="tag tag--muted">录音本身可用</span>
        ) : null}
      </div>
      {structured.strengths && structured.strengths.length ? (
        <div className="structured-report__col">
          <strong>亮点</strong>
          <ul>{structured.strengths.map((s) => <li key={s}>{s}</li>)}</ul>
        </div>
      ) : null}
      {structured.issues && structured.issues.length ? (
        <div className="structured-report__col">
          <strong>主要问题</strong>
          <ul>{structured.issues.map((s) => <li key={s}>{s}</li>)}</ul>
        </div>
      ) : null}
      {structured.per_instrument_notes && Object.keys(structured.per_instrument_notes).length ? (
        <div className="structured-report__col">
          <strong>分轨点评</strong>
          <dl>
            {Object.entries(structured.per_instrument_notes).map(([instr, note]) =>
              note ? (
                <div key={instr} className="per-instr-row">
                  <dt>{INSTRUMENT_LABEL[instr] ?? instr}</dt>
                  <dd>{note}</dd>
                </div>
              ) : null,
            )}
          </dl>
        </div>
      ) : null}
      {structured.disclaimer ? (
        <p className="structured-report__disclaimer">{structured.disclaimer}</p>
      ) : null}
    </div>
  );
}

export function TrackAudioRow({ track }: { track: Track }) {
  const audioUrl = track.file_url ?? api.audioUrl("self", track.instrument);
  return (
    <div className="track-audio-row">
      <div className="track-audio-row__label">{INSTRUMENT_LABEL[track.instrument] ?? track.instrument}</div>
      <audio controls src={audioUrl} preload="none" />
      {track.duration != null ? (
        <small className="track-audio-row__meta">
          {(track.duration / 60).toFixed(1)} 分 · {Math.round(track.sample_rate ?? 0)} Hz
        </small>
      ) : null}
    </div>
  );
}

function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [sessions, setSessions] = useState<RehearsalSession[]>([]);
  const [session, setSession] = useState<RehearsalSession | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [activeProblem, setActiveProblem] = useState<ProblemWindow | null>(null);
  const [report, setReport] = useState<Report | null>(null);
  const [reportMarkdownOpen, setReportMarkdownOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // P2-1: SSE 流式 LLM 报告 state
  const [streamRunning, setStreamRunning] = useState(false);
  const [streamLiveText, setStreamLiveText] = useState<string>("");
  const streamAbortRef = useRef<AbortController | null>(null);
  const pollToken = useRef(0);

  const refreshSessions = async () => {
    const items = await api.sessions();
    setSessions(items);
    return items;
  };

  useEffect(() => {
    void Promise.all([api.health(), api.sessions()])
      .then(([healthResult, sessionResults]) => {
        setHealth(healthResult);
        setSessions(sessionResults);
      })
      .catch((reason: Error) => setError(reason.message));
    return () => {
      pollToken.current += 1;
    };
  }, []);

  const loadAnalysis = async (selected: RehearsalSession) => {
    const result = await api.analysis(selected.id);
    setSession(selected);
    setAnalysis(result);
    setActiveProblem(result.problem_windows[0] ?? null);
    try {
      const reports = await api.reports(selected.id);
      setReport(reports[0] ?? null);
    } catch {
      setReport(null);
    }
  };

  const waitForAnalysis = async (sessionId: string, token: number) => {
    const separatingStages = new Set(["separating_pending", "separating", "separated"]);
    for (let attempt = 0; attempt < MAX_POLL_ATTEMPTS; attempt += 1) {
      await delay(POLL_INTERVAL_MS);
      if (token !== pollToken.current) return;
      const latest = await api.session(sessionId);
      if (token !== pollToken.current) return;
      setSession(latest);
      if (latest.status === "failed") {
        throw new Error(latest.error_message ?? "音频处理失败");
      }
      // If the backend has finished separation and we asked to auto-analyze,
      // it transitions to "uploaded" / "pending" which fall through to the
      // block below. Treat "separated" (no analysis queued) as an intermediate
      // stop: the dashboard will render the separation-only state once, then
      // if we are still waiting we keep polling until it becomes "completed".
      if (separatingStages.has(latest.status)) {
        continue;
      }
      if (latest.status === "uploaded") {
        // Separation finished but auto-analysis was not enqueued. Surface the
        // session as ready for manual analysis — dashboard will show tracks.
        await refreshSessions();
        return;
      }
      if (latest.status === "completed") {
        await loadAnalysis(latest);
        await refreshSessions();
        return;
      }
    }
    throw new Error("页面等待已超时，后台任务可能仍在运行，请稍后从历史记录重新打开。 ");
  };

  const openSession = async (selected: RehearsalSession) => {
    const token = ++pollToken.current;
    setSession(selected);
    setAnalysis(null);
    setActiveProblem(null);
    setReport(null);
    setReportMarkdownOpen(false);
    setError(null);

    const preAnalyze = selected.status === "completed";
    const preSeparateOnly = selected.status === "separated";
    if (preAnalyze || preSeparateOnly) {
      // Load what we have (analysis may or may not exist depending on the flag).
      setBusy(true);
      try {
        if (preAnalyze) await loadAnalysis(selected);
        else {
          // "separated" — show track tiles, no analysis panel yet.
          setSession(selected);
          await refreshSessions();
        }
      } catch (reason) {
        setError(reason instanceof Error ? reason.message : "加载会话失败");
      } finally {
        if (token === pollToken.current) setBusy(false);
      }
      return;
    }

    if (selected.status === "failed" || selected.status === "uploaded") {
      setBusy(false);
      return;
    }

    setBusy(true);
    try {
      await waitForAnalysis(selected.id, token);
    } catch (reason) {
      if (token === pollToken.current) {
        setError(reason instanceof Error ? reason.message : "加载会话失败");
      }
    } finally {
      if (token === pollToken.current) setBusy(false);
    }
  };

  const createAndAnalyze = async (formData: FormData) => {
    const token = ++pollToken.current;
    setBusy(true);
    setError(null);
    setAnalysis(null);
    setActiveProblem(null);
    setReport(null);
    setReportMarkdownOpen(false);
    try {
      const created = await api.createSession(formData);
      setSession(created);
      await api.startAnalysis(created.id);
      setSession({ ...created, status: "pending" });
      await waitForAnalysis(created.id, token);
    } catch (reason) {
      if (token === pollToken.current) {
        setError(reason instanceof Error ? reason.message : "无法创建分析任务");
      }
    } finally {
      if (token === pollToken.current) setBusy(false);
    }
  };

  const separateMixAndAnalyze = async (mix: File, name?: string) => {
    const token = ++pollToken.current;
    setBusy(true);
    setError(null);
    setAnalysis(null);
    setActiveProblem(null);
    setReport(null);
    setReportMarkdownOpen(false);
    try {
      const resp = await api.separateMix(mix, { name, enqueueAnalysis: true });
      const created = await api.session(resp.session_id);
      setSession(created);
      await waitForAnalysis(created.id, token);
    } catch (reason) {
      if (token === pollToken.current) {
        setError(reason instanceof Error ? reason.message : "无法启动混音分离");
      }
    } finally {
      if (token === pollToken.current) setBusy(false);
    }
  };

  const startExistingAnalysis = async () => {
    if (!session) return;
    const token = ++pollToken.current;
    setBusy(true);
    setError(null);
    setAnalysis(null);
    setActiveProblem(null);
    setReport(null);
    setReportMarkdownOpen(false);
    try {
      await api.startAnalysis(session.id);
      setSession({ ...session, status: "pending", error_message: null });
      await waitForAnalysis(session.id, token);
    } catch (reason) {
      if (token === pollToken.current) {
        setError(reason instanceof Error ? reason.message : "无法启动分析");
      }
    } finally {
      if (token === pollToken.current) setBusy(false);
    }
  };

  // P2-1: 取消正在生成的流式报告（前端不再接收，后端仍会继续跑完）
  const stopStreaming = () => {
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
    setStreamRunning(false);
    // 不清 streamLiveText，让用户能看到"已经生成到哪一步"。
  };

  const generateReport = async (preferLlm: boolean) => {
    if (!session) return;
    // 如果已经在流式，先取消
    streamAbortRef.current?.abort();
    setStreamRunning(false);
    setStreamLiveText("");
    setError(null);

    if (!preferLlm) {
      // 模板报告一次性走 POST（不走流式）
      setBusy(true);
      try {
        const r = await api.report(session.id, false);
        setReport(r);
        setReportMarkdownOpen(false);
      } catch (reason) {
        setError(reason instanceof Error ? reason.message : "无法生成报告");
      } finally {
        setBusy(false);
      }
      return;
    }

    // 优先走 SSE 流式
    const abort = new AbortController();
    streamAbortRef.current = abort;
    setStreamRunning(true);
    setBusy(true);

    // SSE 帧解析：浏览器 fetch 的 ReadableStream 逐行读
    async function* _parseSseStream(response: Response): AsyncGenerator<{ event: string; data: string }> {
      const reader = response.body?.getReader();
      if (!reader) throw new Error("Response body 不可读");
      const decoder = new TextDecoder();
      let buffer = "";
      let lastEvent = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        // SSE 事件之间以 \n\n 分隔
        const chunks = buffer.split(/\r?\n\r?\n/);
        buffer = chunks.pop() ?? "";
        for (const rawEvent of chunks) {
          if (!rawEvent.trim()) continue;
          const lines = rawEvent.split(/\r?\n/);
          let evtName = "message";
          const dataLines: string[] = [];
          for (const line of lines) {
            if (line.startsWith(":")) continue; // SSE 注释（心跳帧）
            const colon = line.indexOf(":");
            if (colon < 0) continue;
            const [field, rest] = [line.slice(0, colon), line.slice(colon + 1).replace(/^ /, "")];
            if (field === "event") evtName = rest;
            else if (field === "data") dataLines.push(rest);
          }
          if (dataLines.length === 0) continue;
          const payload = dataLines.join("\n");
          lastEvent = evtName;
          yield { event: evtName, data: payload };
        }
      }
      // flush trailing buffer
      if (buffer.trim()) {
        const lines = buffer.split(/\r?\n/);
        let evtName = "message";
        const dataLines: string[] = [];
        for (const line of lines) {
          if (line.startsWith(":")) continue;
          const colon = line.indexOf(":");
          if (colon < 0) continue;
          const [field, rest] = [line.slice(0, colon), line.slice(colon + 1).replace(/^ /, "")];
          if (field === "event") evtName = rest;
          else if (field === "data") dataLines.push(rest);
        }
        if (dataLines.length > 0) yield { event: evtName, data: dataLines.join("\n") };
      }
    };

    try {
      const response = await api.reportStream(session.id, true);
      if (!response.ok) {
        throw new Error(`报告生成失败 (${response.status})`);
      }
      for await (const { event, data } of _parseSseStream(response)) {
        if (abort.signal.aborted) break;
        if (event === "token") {
          const tok = JSON.parse(data).token;
          setStreamLiveText((prev) => prev + (tok ?? ""));
        } else if (event === "start") {
          const { provider, model_name } = JSON.parse(data);
          console.info(`[stream] start: ${provider} / ${model_name}`);
        } else if (event === "done") {
          const parsed = JSON.parse(data);
          // 后端 done 事件里带 full_text 和 structured，直接当 Report 用
          const finalReport: Report = {
            id: `stream-${Date.now()}`,
            provider: parsed.provider ?? "ollama",
            model_name: parsed.model_name ?? null,
            content: parsed.full_text ?? streamLiveText,
            structured: parsed.structured ?? null,
            created_at: new Date().toISOString(),
          };
          setReport(finalReport);
          setReportMarkdownOpen(false);
          setStreamRunning(false);
          setBusy(false);
          return; // 成功返回
        } else if (event === "error") {
          const { message } = JSON.parse(data);
          throw new Error(message ?? "LLM 后端不可用");
        }
      }
      // 正常情况 loop 内已经 return；跑到这里是流意外结束
      if (!abort.signal.aborted) {
        // 没收到 done 但流结束了——如果有 live text，就拿它当结果
        if (streamLiveText.trim()) {
          const finalReport: Report = {
            id: `stream-${Date.now()}`,
            provider: "ollama",
            model_name: null,
            content: streamLiveText,
            structured: null,
            created_at: new Date().toISOString(),
          };
          setReport(finalReport);
          setReportMarkdownOpen(false);
        }
      }
    } catch (reason) {
      if (abort.signal.aborted) {
        // 用户主动取消
        setStreamRunning(false);
        setBusy(false);
        return;
      }
      // 流式失败 → 回落到一次性 POST（模板报告）
      console.warn("[stream] failed, falling back to POST:", reason);
      try {
        const r = await api.report(session.id, false);
        setReport(r);
        setReportMarkdownOpen(false);
      } catch (fallbackReason) {
        setError(
          fallbackReason instanceof Error
            ? fallbackReason.message
            : reason instanceof Error
              ? reason.message
              : "无法生成报告",
        );
      }
    } finally {
      setStreamRunning(false);
      setBusy(false);
      streamAbortRef.current = null;
    }
  };

  const reset = () => {
    pollToken.current += 1;
    setSession(null);
    setAnalysis(null);
    setActiveProblem(null);
    setReport(null);
    setReportMarkdownOpen(false);
    setBusy(false);
    setError(null);
  };

  const stopWaiting = () => {
    pollToken.current += 1;
    setBusy(false);
    setError("已停止页面轮询，后台任务不会被取消。可稍后从历史记录重新打开。");
  };

  const refreshCurrent = async () => {
    if (!session) return;
    try {
      const latest = await api.session(session.id);
      await openSession(latest);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "刷新状态失败");
    }
  };

  const deleteCurrentSession = async () => {
    if (!session || !window.confirm(`确定删除“${session.name}”及其本地音频吗？`)) return;
    pollToken.current += 1;
    setBusy(true);
    setError(null);
    try {
      await api.deleteSession(session.id);
      await refreshSessions();
      reset();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "删除会话失败");
      setBusy(false);
    }
  };

  const exportAnalysis = () => {
    if (!session || !analysis) return;
    downloadText(
      `${session.name}-analysis.json`,
      JSON.stringify(analysis, null, 2),
      "application/json;charset=utf-8",
    );
  };

  const exportReport = () => {
    if (!session || !analysis) return;
    downloadText(
      `${session.name}-report.txt`,
      report?.content ?? analysis.template_report,
      "text/plain;charset=utf-8",
    );
  };

  const statusStatusText = useMemo(() => {
    if (!session) return null;
    switch (session.status) {
      case "separating_pending":
        return "排队分离中";
      case "separating":
        return "6-stems 分离中";
      case "separated":
        return "分离完成，等待分析";
      default:
        return null;
    }
  }, [session]);

  const separatedTracks = useMemo(
    () =>
      session
        ? session.tracks.filter((t) => SEPARATED_INSTRUMENTS.includes(t.instrument))
        : [],
    [session],
  );

  const markdownContent = report?.content ?? analysis?.template_report ?? "";
  const structuredReport = report?.structured ?? null;
  const backendLabel = health?.llm_backend && health.llm_backend !== "disabled"
    ? `LLM ${health.llm_backend}`
    : "LLM 未配置";
  const demucsLabel = health?.demucs_enabled
    ? `${health.demucs_stems ?? 6}-stems ${health.demucs_model ?? ""} · 已分离 ${health.separations_count ?? 0}`
    : null;
  const diskLabel = health?.disk_usage_bytes
    ? `${(health.disk_usage_bytes / 1024 / 1024).toFixed(1)} MB`
    : null;

  return (
    <div className="app-shell">
      <header className="topbar">
        <button className="brand" onClick={reset}>
          <span className="brand__mark"><i /><i /><i /></span>
          <span><strong>BandSync</strong><small>REHEARSAL ANALYZER</small></span>
        </button>
        <div className="topbar__status">
          <span className={`status-dot ${health ? "is-online" : ""}`} />
          {health ? "离线分析引擎就绪" : "正在连接分析引擎"}
          <span className="topbar__divider" />
          {demucsLabel ? <span>{demucsLabel}</span> : null}
          {demucsLabel ? <span className="topbar__divider" /> : null}
          <span>{backendLabel}</span>
          {diskLabel ? <><span className="topbar__divider" /><span>{diskLabel}</span></> : null}
        </div>
      </header>

      <main className="workspace">
        <aside className="sidebar">
          <button className="button button--new" onClick={reset}>＋ 新建分析</button>
          <div className="sidebar__label">RECENT SESSIONS</div>
          <div className="session-list">
            {sessions.map((item) => (
              <button
                key={item.id}
                className={`session-item ${session?.id === item.id ? "is-active" : ""}`}
                onClick={() => void openSession(item)}
              >
                <span className={`session-item__status status-${item.status}`} />
                <span>
                  <strong>{item.name}</strong>
                  <small>{new Date(item.created_at).toLocaleDateString()}</small>
                </span>
              </button>
            ))}
            {sessions.length === 0 ? <p className="sidebar__empty">还没有排练记录</p> : null}
          </div>
          <div className="sidebar__foot">
            <strong>分析边界</strong>
            <p>只测量鼓速稳定性与共享瞬态接近程度，不判断错音、音乐意图或责任。</p>
          </div>
        </aside>

        <div className="content">
          {error ? <div className="error-banner"><strong>状态提示</strong>{error}</div> : null}

          {!session && !analysis ? (
            <UploadPanel
              busy={busy}
              demucsEnabled={Boolean(health?.demucs_enabled)}
              onSubmit={createAndAnalyze}
              onSeparate={separateMixAndAnalyze}
            />
          ) : null}

          {session && !analysis && session.status === "failed" ? (
            <section className="processing processing--failed panel">
              <div className="failure-mark">!</div>
              <div className="eyebrow">TASK FAILED</div>
              <h2>这次任务没有完成</h2>
              <p>{session.error_message ?? "处理过程意外中断，可以重新使用已上传的音轨。"}</p>
              <div className="state-actions">
                <button className="button button--primary" disabled={busy} onClick={() => void startExistingAnalysis()}>
                  重新分析
                </button>
                <button className="button button--danger" disabled={busy} onClick={() => void deleteCurrentSession()}>
                  删除会话
                </button>
              </div>
            </section>
          ) : null}

          {session && !analysis && session.status === "uploaded" ? (
            <section className="processing panel">
              <div className="eyebrow">TRACKS UPLOADED</div>
              <h2>音轨已经保存，可以开始离线分析</h2>
              <p>鼓轨将作为动态时间参考，Bass 与可选 Guitar 仅比较高置信度共享瞬态。</p>
              <div className="state-actions">
                <button className="button button--primary" disabled={busy} onClick={() => void startExistingAnalysis()}>
                  开始分析
                </button>
                <button className="button button--danger" disabled={busy} onClick={() => void deleteCurrentSession()}>
                  删除会话
                </button>
              </div>
            </section>
          ) : null}

          {session && !analysis && ["pending", "processing", "separating_pending", "separating"].includes(session.status) ? (
            <section className="processing panel">
              <div className="processing__visual"><span /><span /><span /><span /><span /></div>
              <div className="eyebrow">{(statusStatusText ?? session.status).toUpperCase()}</div>
              <h2>
                {session.status.startsWith("separating")
                  ? "正在把混音拆成 6 个独立轨"
                  : "正在听取多轨之间的时间关系"}
              </h2>
              <p>
                {session.status.startsWith("separating")
                  ? "Demucs 子进程运行在独立的 Python 3.10 环境；AMD 卡走 ZLUDA shim。10 分钟混音约 15–30 秒。"
                  : "逐轨提取鼓 Beat、共享瞬态和局部速度。长录音可能需要几分钟。"}
              </p>
              {busy ? <div className="progress"><i /></div> : null}
              <div className="state-actions">
                {busy ? (
                  <button className="button button--ghost" onClick={stopWaiting}>停止页面等待</button>
                ) : (
                  <button className="button button--ghost" onClick={() => void refreshCurrent()}>刷新任务状态</button>
                )}
              </div>
            </section>
          ) : null}

          {session && !analysis && session.status === "separated" ? (
            <section className="processing panel">
              <div className="eyebrow">SEPARATION READY</div>
              <h2>混音已拆成 6 轨，可以开始多轨分析</h2>
              <p>试听下方的分离产物，满意后点"开始分析"。</p>
              {separatedTracks.length ? (
                <div className="track-audio-list">
                  {separatedTracks.map((t) => <TrackAudioRow key={t.id} track={t} />)}
                </div>
              ) : null}
              <div className="state-actions">
                <button className="button button--primary" disabled={busy} onClick={() => void startExistingAnalysis()}>
                  开始分析
                </button>
                <button className="button button--danger" disabled={busy} onClick={() => void deleteCurrentSession()}>
                  删除会话
                </button>
              </div>
            </section>
          ) : null}

          {session && analysis ? (
            <div className="dashboard">
              <div className="dashboard__heading">
                <div>
                  <div className="eyebrow">
                    {analysis.analysis_mode === "mono" ? "MONO ANALYSIS · V" : "SESSION ANALYSIS · V"}
                    {analysis.analysis_version}
                  </div>
                  <h1>{session.name}</h1>
                  <p>
                    {analysis.analysis_mode === "mono"
                      ? `混音单轨分析 · 全局约 ${analysis.global_metrics.tempo.average_bpm?.toFixed(1) ?? "—"} BPM · ${(analysis.duration / 60).toFixed(1)} 分钟 · 精度 ±2–5 秒`
                      : `鼓轨动态参考 · ${analysis.reference.beat_count} 个 Beat · ${(analysis.duration / 60).toFixed(1)} 分钟`}
                  </p>
                </div>
                <div className="dashboard-actions">
                  <button className="button button--ghost" onClick={exportAnalysis}>
                    导出 JSON
                  </button>
                  <button className="button button--ghost" disabled={busy} onClick={() => void startExistingAnalysis()}>
                    重新分析
                  </button>
                  <button className="button button--danger" disabled={busy} onClick={() => void deleteCurrentSession()}>
                    删除
                  </button>
                  <button className="button button--primary" onClick={reset}>分析新排练</button>
                </div>
              </div>

              {separatedTracks.length ? (
                <section className="panel dashboard-panel">
                  <div className="section-heading">
                    <div>
                      <div className="eyebrow">SEPARATED STEMS</div>
                      <h2>6 轨分离产物（Demucs）</h2>
                    </div>
                    <span>HTDemucs4_6stems · {separatedTracks.length} 轨</span>
                  </div>
                  <div className="track-audio-list">
                    {separatedTracks.map((t) => <TrackAudioRow key={t.id} track={t} />)}
                  </div>
                </section>
              ) : null}

              <MetricCards
                tempo={analysis.global_metrics.tempo}
                tracks={analysis.analysis_mode === "mono" ? undefined : analysis.global_metrics.tracks}
                isMono={analysis.analysis_mode === "mono"}
              />

              <section className="panel dashboard-panel">
                <div className="section-heading">
                  <div>
                    <div className="eyebrow">
                      {analysis.analysis_mode === "mono" ? "BEAT INTERVAL TREND" : "TEMPO CARRIER"}
                    </div>
                    <h2>
                      {analysis.analysis_mode === "mono" ? "拍间隔趋势 / 瞬时 BPM" : "鼓轨局部速度"}
                    </h2>
                  </div>
                  <span>
                    {analysis.analysis_mode === "mono"
                      ? `范围 ${analysis.global_metrics.tempo.tempo_range_bpm?.toFixed(1) ?? "—"} BPM`
                      : `范围 ${analysis.global_metrics.tempo.tempo_range_bpm?.toFixed(1) ?? "—"} BPM`}
                  </span>
                </div>
                <TempoChart points={analysis.tempo_curve} duration={analysis.duration} />
              </section>

              <section className="panel dashboard-panel">
                <div className="section-heading">
                  <div>
                    <div className="eyebrow">PROBLEM WINDOWS</div>
                    <h2>
                      {analysis.analysis_mode === "mono" ? "值得复听的节奏异常时间段" : "值得复听的时间段"}
                    </h2>
                  </div>
                  <span>{analysis.problem_windows.length} 个窗口</span>
                </div>
                <ProblemTimeline
                  sessionId={session.id}
                  duration={analysis.duration}
                  problems={analysis.problem_windows}
                  tracks={session.tracks}
                  active={activeProblem}
                  onSelect={setActiveProblem}
                  isMono={analysis.analysis_mode === "mono"}
                />
              </section>

              <section className="panel report-panel">
                <div className="section-heading">
                  <div><div className="eyebrow">EVIDENCE REPORT</div><h2>结构化排练复盘</h2></div>
                  <div className="report-actions">
                    <button className="button button--ghost" disabled={busy} onClick={() => void generateReport(false)}>
                      生成规则报告
                    </button>
                    {health?.llm_enabled ? (
                      streamRunning ? (
                        <button className="button button--danger" onClick={stopStreaming}>
                          取消生成（已生成 {streamLiveText.length} 字）
                        </button>
                      ) : (
                        <button className="button button--primary" disabled={busy} onClick={() => void generateReport(true)}>
                          可选 LLM 润色
                        </button>
                      )
                    ) : null}
                  </div>
                </div>
                <div className="report-content">
                  {streamRunning ? (
                    <div className="stream-live">
                      <div className="stream-live__cursor" aria-hidden="true" />
                      {streamLiveText ? (
                        streamLiveText.split("\n").map((line, i) =>
                          line ? <p key={i}>{line}</p> : null,
                        )
                      ) : (
                        <p className="stream-live__hint">
                          正在调用本地 LLM（qwen2.5:1.5B）… 通常 3–5 秒出首条
                        </p>
                      )}
                    </div>
                  ) : structuredReport && !reportMarkdownOpen ? (
                    <StructuredReportView structured={structuredReport} />
                  ) : (
                    markdownContent.split("\n").map((line, index) =>
                      line ? <p key={`${index}-${line}`}>{line}</p> : null,
                    )
                  )}
                </div>
                <footer>
                  来源：{report?.provider ?? "内置确定性模板"}
                  {report?.model_name ? ` · ${report.model_name}` : ""}
                  {structuredReport ? (
                    <span className="report-toggle-wrap">
                      <button
                        className="button button--ghost report-toggle"
                        onClick={() => setReportMarkdownOpen((v) => !v)}
                      >
                        {reportMarkdownOpen ? "← 返回结构化视图" : "查看原始 markdown →"}
                      </button>
                    </span>
                  ) : null}
                  <span className="report-disclaimer"> · 所有结论均应回到时间轴试听确认</span>
                </footer>
                <button className="button button--ghost report-export" onClick={exportReport}>
                  导出当前报告
                </button>
              </section>

              {analysis.quality.warnings.length ? (
                <section className="quality-warnings">
                  <strong>数据质量提示</strong>
                  <ul>{analysis.quality.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>
                </section>
              ) : null}
            </div>
          ) : null}
        </div>
      </main>
    </div>
  );
}

export default App;


