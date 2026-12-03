export type Instrument =
  | "drums"
  | "bass"
  | "guitar"
  | "vocals"
  | "piano"
  | "other"
  | "mix";

export interface Track {
  id: string;
  instrument: Instrument;
  original_filename: string;
  sample_rate: number | null;
  duration: number | null;
  /** Absolute URL produced by the backend; the frontend does not need to re-assemble it. */
  file_url?: string | null;
}

export type SessionStatus =
  | "uploaded"
  | "pending"
  | "processing"
  | "separating_pending"
  | "separating"
  | "separated"
  | "completed"
  | "failed";

export interface RehearsalSession {
  id: string;
  name: string;
  status: SessionStatus;
  error_message: string | null;
  analysis_mode: "mono" | "multi" | null;
  created_at: string;
  updated_at: string;
  tracks: Track[];
}

export interface SeparateResponse {
  session_id: string;
  status: string;
  enqueue_analysis: boolean;
}

export interface SyncMetrics {
  matched_count: number;
  target_event_count: number;
  reference_event_count: number;
  coverage_pct: number;
  reference_coverage_pct: number;
  data_confidence: number;
  median_offset_ms: number | null;
  mean_abs_offset_ms: number | null;
  median_abs_offset_ms: number | null;
  p95_abs_offset_ms: number | null;
  offset_std_ms: number | null;
  within_good_pct: number | null;
  within_warning_pct: number | null;
}

export interface TempoMetrics {
  average_bpm: number | null;
  median_bpm: number | null;
  tempo_cv_pct: number | null;
  tempo_range_bpm: number | null;
  sample_count: number;
}

export interface AnalysisWindow {
  start: number;
  end: number;
  tempo: TempoMetrics;
  tracks: Record<string, SyncMetrics>;
  score: number;
  reasons: string[];
  confidence: number;
  severity?: string;
  drift_pct?: number;
  jitter_mad_ms?: number;
  jitter_peak_dev_ms?: number;
  max_jump_ratio?: number;
}

export interface ProblemWindow {
  id: string;
  start: number;
  end: number;
  severity: "low" | "medium" | "high";
  score: number;
  reasons: string[];
  confidence?: number;
  kind?: "drift" | "jitter";
  drift_pct?: number;
  jitter_mad_ms?: number;
}

export interface AnalysisResult {
  analysis_version: string;
  analysis_mode?: "mono" | "multi";
  generated_at: string;
  duration: number;
  reference: {
    instrument: "drums" | "mix";
    method: string;
    estimated_tempo_bpm: number;
    beat_count: number;
    onset_count: number;
  };
  global_metrics: {
    tempo: TempoMetrics;
    tracks: Record<string, SyncMetrics>;
    onset_counts: Record<string, number>;
  };
  tempo_curve: Array<{ time: number; bpm: number }>;
  windows: AnalysisWindow[];
  problem_windows: ProblemWindow[];
  quality: { warnings: string[]; scope: string };
  template_report: string;
}

export interface Health {
  status: string;
  llm_enabled: boolean;
  /** "ollama" | "remote" | "ollama+remote" | "disabled" */
  llm_backend?: string;
  demucs_enabled?: boolean;
  /** e.g. "HTDemucs4_6stems.th" — null when demucs disabled */
  demucs_model?: string | null;
  demucs_stems?: number;
  separations_count?: number;
  disk_usage_bytes?: number;
  analysis_mode: string;
}

export interface ReportStructured {
  overall_rating?: number | null;
  strengths?: string[];
  issues?: string[];
  per_instrument_notes?: Record<string, string>;
  worth_rehearing?: boolean;
  disclaimer?: string;
  [key: string]: unknown;
}

export interface Report {
  id: string;
  provider: string;
  model_name: string | null;
  content: string;
  created_at: string;
  structured?: ReportStructured | null;
}
