import type {
  AnalysisResult,
  Health,
  RehearsalSession,
  Report,
  SeparateResponse,
} from "./types";

const API_ROOT = "/api";

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_ROOT}${url}`, init);
  if (!response.ok) {
    let message = `请求失败 (${response.status})`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) message = body.detail;
    } catch {
      // Keep the HTTP fallback when the response is not JSON.
    }
    throw new Error(message);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  health: () => request<Health>("/health"),
  sessions: () => request<RehearsalSession[]>("/sessions"),
  session: (id: string) => request<RehearsalSession>(`/sessions/${id}`),
  analysis: (id: string) => request<AnalysisResult>(`/sessions/${id}/analysis`),
  createSession: (formData: FormData) =>
    request<RehearsalSession>("/sessions", { method: "POST", body: formData }),
  startAnalysis: (id: string) =>
    request<{ session_id: string; status: string }>(`/sessions/${id}/analyze`, {
      method: "POST",
    }),
  /** Upload a mix, run HTDemucs4_6stems separation, optionally enqueue analysis. */
  separateMix: (
    mix: File,
    opts?: { name?: string; enqueueAnalysis?: boolean },
  ): Promise<SeparateResponse> => {
    const form = new FormData();
    form.append("mix", mix);
    if (opts?.name) form.append("name", opts.name);
    form.append("enqueue_analysis", String(opts?.enqueueAnalysis ?? true));
    return request("/sessions/separate", { method: "POST", body: form });
  },
  /** Re-separate an existing mix session that already has a `mix` track. */
  separateExisting: (
    id: string,
    opts?: { name?: string; enqueueAnalysis?: boolean },
  ): Promise<SeparateResponse> =>
    request(`/sessions/${id}/separate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: opts?.name ?? "",
        enqueue_analysis: opts?.enqueueAnalysis ?? true,
      }),
    }),
  report: (id: string, preferLlm: boolean) =>
    request<Report>(`/sessions/${id}/report`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prefer_llm: preferLlm }),
    }),
  /** SSE 流式报告生成。返回 Response 对象，调用方自行解析 EventSource 帧。 */
  reportStream: (id: string, preferLlm: boolean): Promise<Response> => {
    const url = `${API_ROOT}/sessions/${id}/report/stream?prefer_llm=${preferLlm}`;
    return fetch(url);
  },
  reports: (id: string) => request<Report[]>(`/sessions/${id}/reports`),
  deleteSession: (id: string) =>
    request<void>(`/sessions/${id}`, { method: "DELETE" }),
  /** Fallback; prefer using Track.file_url from the session response. */
  audioUrl: (id: string, instrument: string) =>
    `${API_ROOT}/sessions/${id}/tracks/${instrument}/audio`,
};
