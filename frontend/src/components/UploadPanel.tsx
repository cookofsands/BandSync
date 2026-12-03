import { type FormEvent, useState } from "react";

interface UploadPanelProps {
  busy: boolean;
  demucsEnabled: boolean;
  onSubmit: (formData: FormData) => Promise<void>;
  onSeparate: (mix: File, name?: string) => Promise<void>;
}

type Mode = "mono" | "multi";

interface FileFieldProps {
  label: string;
  hint: string;
  required?: boolean;
  file: File | null;
  onChange: (file: File | null) => void;
}

function FileField({ label, hint, required, file, onChange }: FileFieldProps) {
  return (
    <label className={`file-field ${file ? "file-field--ready" : ""}`}>
      <input
        type="file"
        accept="audio/*,.wav,.mp3,.m4a,.flac"
        required={required}
        onChange={(event) => onChange(event.target.files?.[0] ?? null)}
      />
      <span className="file-field__icon">{file ? "✓" : "+"}</span>
      <span>
        <strong>{label}</strong>
        <small>{file?.name ?? hint}</small>
      </span>
    </label>
  );
}

export function UploadPanel({ busy, demucsEnabled, onSubmit, onSeparate }: UploadPanelProps) {
  const [mode, setMode] = useState<Mode>("mono");
  const [name, setName] = useState("");
  const [mix, setMix] = useState<File | null>(null);
  const [drums, setDrums] = useState<File | null>(null);
  const [bass, setBass] = useState<File | null>(null);
  const [guitar, setGuitar] = useState<File | null>(null);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const formData = new FormData();
    formData.append("name", name.trim() || `排练 ${new Date().toLocaleDateString()}`);
    if (mode === "mono") {
      if (!mix) return;
      formData.append("mix", mix);
    } else {
      if (!drums || !bass) return;
      formData.append("drums", drums);
      formData.append("bass", bass);
      if (guitar) formData.append("guitar", guitar);
    }
    await onSubmit(formData);
  };

  const separateAndAnalyze = async () => {
    if (!mix) return;
    await onSeparate(mix, name.trim() || undefined);
  };

  return (
    <section className="upload-card panel">
      <div className="upload-tabs">
        <button
          type="button"
          className={`upload-tab ${mode === "mono" ? "upload-tab--active" : ""}`}
          onClick={() => setMode("mono")}
        >
          单轨分析
        </button>
        <button
          type="button"
          className={`upload-tab ${mode === "multi" ? "upload-tab--active" : ""}`}
          onClick={() => setMode("multi")}
        >
          多轨分析
        </button>
      </div>

      {mode === "mono" ? (
        <>
          <h1>只给一段排练录音，定位节奏飘了的时间段</h1>
          <p className="upload-card__lead">
            上传一段完整的乐队排练混音（WAV / MP3 / M4A）。系统在 ±2–5 秒窗口粒度上
            识别持续渐快/渐慢和局部节奏波动，不做小节或拍级判断。
          </p>
          <form onSubmit={submit}>
            <label className="name-field">
              <span>排练名称</span>
              <input
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder="例如：8 月 28 日 · 新歌排练"
                maxLength={160}
              />
            </label>
            <div className="file-grid file-grid--single">
              <FileField
                label="Mixed Rehearsal · 混音"
                hint="必需，WAV / MP3 / M4A"
                required
                file={mix}
                onChange={setMix}
              />
            </div>
            <div className="upload-card__footer">
              <span>
                离线 CPU 分析 · 结果精度 ±2–5 秒
                {demucsEnabled ? <em className="tag tag--muted">可选 6-stems 分离</em> : null}
              </span>
              <div className="upload-card__actions">
                {demucsEnabled ? (
                  <button
                    type="button"
                    className="button button--ghost"
                    disabled={busy || !mix}
                    onClick={separateAndAnalyze}
                    title="先 Demucs 自动拆 6 轨，再做多轨分析"
                  >
                    {busy ? "处理中…" : "一键分离 + 分析"}
                  </button>
                ) : null}
                <button className="button button--primary" disabled={busy || !mix}>
                  {busy ? <span className="spinner" /> : null}
                  {busy ? "正在上传" : "开始分析"}
                </button>
              </div>
            </div>
          </form>
        </>
      ) : (
        <>
          <h1>听见乐队没有锁住的瞬间</h1>
          <p className="upload-card__lead">
            上传同一 DAW 时间点导出的多轨 WAV。鼓作为动态参考，系统分析速度波动与共享瞬态同步。
          </p>
          <form onSubmit={submit}>
            <label className="name-field">
              <span>排练名称</span>
              <input
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder="例如：8 月 26 日 · 新歌排练"
                maxLength={160}
              />
            </label>
            <div className="file-grid">
              <FileField
                label="Drums · 参考轨"
                hint="必需，同步 WAV"
                required
                file={drums}
                onChange={setDrums}
              />
              <FileField
                label="Bass"
                hint="必需，同步 WAV"
                required
                file={bass}
                onChange={setBass}
              />
              <FileField
                label="Rhythm Guitar"
                hint="可选，同步 WAV"
                file={guitar}
                onChange={setGuitar}
              />
            </div>
            <div className="upload-card__footer">
              <span>离线 CPU 分析 · 不判断错音或责任</span>
              <button
                className="button button--primary"
                disabled={busy || !drums || !bass}
              >
                {busy ? <span className="spinner" /> : null}
                {busy ? "正在上传" : "开始分析"}
              </button>
            </div>
          </form>
        </>
      )}
    </section>
  );
}
