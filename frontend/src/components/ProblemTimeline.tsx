import { useEffect, useRef } from "react";
import { api } from "../api";
import type { Instrument, ProblemWindow, Track } from "../types";

interface ProblemTimelineProps {
  sessionId: string;
  duration: number;
  problems: ProblemWindow[];
  tracks: Track[];
  active: ProblemWindow | null;
  onSelect: (problem: ProblemWindow) => void;
  isMono?: boolean;
}

function time(value: number) {
  const minutes = Math.floor(value / 60);
  const seconds = Math.floor(value % 60);
  return `${minutes}:${seconds.toString().padStart(2, "0")}`;
}

function SegmentAudio({
  sessionId,
  instrument,
  start,
  end,
}: {
  sessionId: string;
  instrument: Instrument;
  start: number;
  end: number;
}) {
  const reference = useRef<HTMLAudioElement>(null);
  useEffect(() => {
    const player = reference.current;
    if (!player) return;
    const seek = () => {
      player.currentTime = start;
    };
    const keepInsideSegment = () => {
      if (player.currentTime < start || player.currentTime >= end) seek();
    };
    const stopAtEnd = () => {
      if (player.currentTime >= end) player.pause();
    };
    if (player.readyState >= 1) seek();
    player.addEventListener("loadedmetadata", seek);
    player.addEventListener("play", keepInsideSegment);
    player.addEventListener("timeupdate", stopAtEnd);
    return () => {
      player.removeEventListener("loadedmetadata", seek);
      player.removeEventListener("play", keepInsideSegment);
      player.removeEventListener("timeupdate", stopAtEnd);
    };
  }, [start, end]);

  return (
    <div className="segment-audio">
      <span>{instrument}</span>
      <audio ref={reference} controls preload="metadata" src={api.audioUrl(sessionId, instrument)} />
    </div>
  );
}

function problemKindLabel(kind?: string) {
  if (kind === "drift") return "持续渐快/渐慢";
  if (kind === "jitter") return "局部节奏波动";
  return "节奏异常";
}

export function ProblemTimeline({
  sessionId,
  duration,
  problems,
  tracks,
  active,
  onSelect,
  isMono,
}: ProblemTimelineProps) {
  return (
    <div>
      <div className="timeline-ruler">
        <span>0:00</span>
        <span>{time(duration / 2)}</span>
        <span>{time(duration)}</span>
      </div>
      <div className="timeline-track">
        <div className="timeline-track__progress" />
        {problems.map((problem) => (
          <button
            key={problem.id}
            className={`timeline-event timeline-event--${problem.severity} ${
              active?.id === problem.id ? "is-active" : ""
            }`}
            style={{
              left: `${(problem.start / duration) * 100}%`,
              width: `${Math.max(1.4, ((problem.end - problem.start) / duration) * 100)}%`,
            }}
            onClick={() => onSelect(problem)}
            title={problem.reasons.join("；")}
          />
        ))}
      </div>
      {problems.length === 0 ? (
        <div className="empty-state">
          {isMono
            ? "当前阈值下没有发现证据充分的节奏异常窗口。"
            : "当前阈值下没有发现证据充分的问题窗口。"}
        </div>
      ) : null}
      {active ? (
        <div className="problem-detail">
          <div>
            <div className="eyebrow">
              {isMono ? "RHYTHM ANOMALY" : "FOCUS WINDOW"} ·{" "}
              {active.severity.toUpperCase()}
              {active.kind ? ` · ${problemKindLabel(active.kind)}` : ""}
            </div>
            <h3>
              {time(active.start)}–{time(active.end)}
            </h3>
            <ul>
              {active.reasons.map((reason) => (
                <li key={reason}>{reason}</li>
              ))}
            </ul>
            <small>
              {isMono
                ? "单轨粗粒度分析 · 精度 ±2–5 秒 · 请回到录音中人工确认"
                : `数据置信度 ${((active.confidence ?? 1) * 100).toFixed(0)}%`}
            </small>
          </div>
          {tracks.length > 0 ? (
            <div className="segment-list">
              {tracks.map((track) => (
                <SegmentAudio
                  key={track.id}
                  sessionId={sessionId}
                  instrument={track.instrument}
                  start={active.start}
                  end={active.end}
                />
              ))}
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
