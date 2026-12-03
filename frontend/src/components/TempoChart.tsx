interface TempoChartProps {
  points: Array<{ time: number; bpm: number }>;
  duration: number;
}

export function TempoChart({ points, duration }: TempoChartProps) {
  const width = 900;
  const height = 220;
  const padding = 28;
  if (points.length < 2) {
    return <div className="empty-state">鼓轨没有产生足够的局部速度数据。</div>;
  }

  const bpmValues = points.map((point) => point.bpm);
  const rawMin = Math.min(...bpmValues);
  const rawMax = Math.max(...bpmValues);
  const margin = Math.max(2, (rawMax - rawMin) * 0.2);
  const minimum = rawMin - margin;
  const maximum = rawMax + margin;
  const range = Math.max(1, maximum - minimum);
  const path = points
    .map((point, index) => {
      const x = padding + (point.time / Math.max(duration, 1)) * (width - padding * 2);
      const y = height - padding - ((point.bpm - minimum) / range) * (height - padding * 2);
      return `${index === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <div className="tempo-chart">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="鼓轨局部 BPM 曲线">
        <defs>
          <linearGradient id="tempoFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#b6f36b" stopOpacity="0.34" />
            <stop offset="1" stopColor="#b6f36b" stopOpacity="0" />
          </linearGradient>
        </defs>
        {[0, 0.5, 1].map((ratio) => {
          const y = padding + ratio * (height - padding * 2);
          return <line key={ratio} x1={padding} y1={y} x2={width - padding} y2={y} />;
        })}
        <path
          className="tempo-chart__fill"
          d={`${path} L${width - padding},${height - padding} L${padding},${height - padding} Z`}
        />
        <path className="tempo-chart__line" d={path} />
        <text x={padding} y={18}>{maximum.toFixed(0)} BPM</text>
        <text x={padding} y={height - 7}>{minimum.toFixed(0)} BPM</text>
        <text x={width - padding} y={height - 7} textAnchor="end">
          {(duration / 60).toFixed(1)} min
        </text>
      </svg>
    </div>
  );
}
