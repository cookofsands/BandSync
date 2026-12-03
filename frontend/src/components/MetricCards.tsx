import type { SyncMetrics, TempoMetrics } from "../types";

interface MetricCardsProps {
  tempo: TempoMetrics;
  tracks?: Record<string, SyncMetrics>;
  isMono?: boolean;
}

const label: Record<string, string> = { bass: "Bass ↔ Drums", guitar: "Guitar ↔ Drums" };

function value(number: number | null, suffix: string, digits = 1) {
  return number === null ? "—" : `${number.toFixed(digits)}${suffix}`;
}

export function MetricCards({ tempo, tracks, isMono }: MetricCardsProps) {
  if (isMono) {
    return (
      <div className="metric-grid">
        <article className="metric-card metric-card--accent">
          <span className="metric-card__label">ESTIMATED TEMPO</span>
          <strong>{value(tempo.average_bpm, "")}</strong>
          <span className="metric-card__unit">BPM（中值）</span>
          <footer>
            <span>变异 CV</span>
            <b>{value(tempo.tempo_cv_pct, "%")}</b>
          </footer>
        </article>
        <article className="metric-card">
          <span className="metric-card__label">TEMPO RANGE</span>
          <strong>{value(tempo.tempo_range_bpm, "–", 1)}</strong>
          <span className="metric-card__unit">BPM 区间</span>
          <footer>
            <span>有效拍数</span>
            <b>{tempo.sample_count}</b>
          </footer>
        </article>
        <article className="metric-card">
          <span className="metric-card__label">ANALYSIS MODE</span>
          <strong>MONO</strong>
          <span className="metric-card__unit">单轨粗粒度</span>
          <footer>
            <span>定位精度</span>
            <b>±2–5 秒</b>
          </footer>
        </article>
      </div>
    );
  }

  return (
    <div className="metric-grid">
      <article className="metric-card metric-card--accent">
        <span className="metric-card__label">DRUM TEMPO</span>
        <strong>{value(tempo.average_bpm, "")}</strong>
        <span className="metric-card__unit">BPM</span>
        <footer>
          <span>局部 CV</span>
          <b>{value(tempo.tempo_cv_pct, "%")}</b>
        </footer>
      </article>
      {(tracks && Object.entries(tracks).length > 0
        ? Object.entries(tracks)
        : []
      ).map(([instrument, metric]) => (
        <article className="metric-card" key={instrument}>
          <span className="metric-card__label">{label[instrument] ?? instrument}</span>
          <strong>{value(metric.median_abs_offset_ms, "")}</strong>
          <span className="metric-card__unit">ms 中位绝对偏移</span>
          <footer>
            <span>{metric.matched_count} 个匹配 · 目标/鼓覆盖率</span>
            <b>{metric.coverage_pct.toFixed(0)}% / {metric.reference_coverage_pct.toFixed(0)}%</b>
          </footer>
        </article>
      ))}
    </div>
  );
}
