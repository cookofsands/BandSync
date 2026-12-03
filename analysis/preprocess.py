"""输入音频预处理 —— 让任何录音环境都能稳定工作。

三大职责：
1. **pre/post roll trimming**：自动裁掉开头/结尾没人演奏的说话/调琴部分。
2. **signal quality assessment**：判断 stem 信号是否可用（A/B/C/D），
   区分"正常信号偏弱" vs "Demucs 分离失败全静音"。
3. **自适应策略**：给下游 pipeline（beat_track / chroma_pitch）调参数。

关键设计决策（基于 2026-09-01 的 39×6=234 个 stem 实测）：
- 不同 stem_kind 的 base med_rms 差异巨大（guitar 正常 -25dB vs piano 正常 -77dB），
  所以 grade 判定必须 **stem-conditional**，不能一刀切。
- grade=D 的定义从"录音环境差"改成"stem 基本是静音，Demucs 可能没分出来"。
- trim 用相对门限（median-18dB），对正常环境和全静音 stem 都安全。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import librosa
except ImportError:  # pragma: no cover - will fail later anyway
    librosa = None


# ---------------------------------------------------------------------------
# stem 类型 → 正常 med_rms 范围 + "分离失败"阈值（基于实测）
# ---------------------------------------------------------------------------
# 格式: (正常范围下界, 正常范围上界, 分离失败阈值)
# 低于"分离失败阈值" → grade=D
# 高于下界且在上界内 → grade=A/B
# 介于失败阈值和下界之间 → grade=C（信号偏弱）
_STEM_RMS_THRESHOLDS: dict[str, tuple[float, float, float]] = {
    #              (正常下限,  正常上限,  分离失败阈值)
    "guitar": (-40.0, -14.0, -50.0),  # 39首里只有帝国理工那首 < -50
    "bass": (-55.0, -15.0, -70.0),
    "drums": (-55.0, -21.0, -70.0),
    "vocals": (-45.0, -16.0, -60.0),
    "piano": (-90.0, -35.0, -95.0),  # piano 本来就大部分小声，阈值最松
    "other": (-80.0, -30.0, -95.0),  # other 波动大，阈值最松
    "generic": (-40.0, -14.0, -55.0),  # fallback
}


# ---------------------------------------------------------------------------
# 质量评估 dataclass
# ---------------------------------------------------------------------------
@dataclass
class RecordingQuality:
    """录音 / stem 信号质量指标。

    grade 语义：
      A  信号饱满干净，可信度高
      B  正常可用，精度中等
      C  信号偏弱 / 糊墙，可用但建议注意
      D  严重偏弱 / 全静音，极可能是 Demucs 分离失败，结果不可信
    """

    # ---- Trim 元信息 ----
    duration_s: float = 0.0
    kept_s: float = 0.0
    trimmed_head_s: float = 0.0
    trimmed_tail_s: float = 0.0

    # ---- 核心信号特征 ----
    rms_db_median: float = -100.0
    rms_db_p90: float = -100.0
    rms_db_p10: float = -100.0
    dyn_range_db: float = 0.0
    low_energy_ratio: float = 0.0  # 0-500Hz / 全频谱（高=糊墙）
    spectral_centroid_hz: float = 0.0
    headroom_db: float = 0.0  # -P90（离削波裕量）
    speech_ratio: float = 0.0

    # ---- 判定结果 ----
    stem_kind: str = "generic"  # 用于 stem-conditional 阈值
    grade: str = "B"  # A/B/C/D
    # deprecated alias: 之前叫 env_type，现在 grade 更准确描述"信号可用性"
    env_type: str = "signal"  # 保留字段兼容旧引用

    @property
    def is_usable(self) -> bool:
        """grade != D 就当可用。"""
        return self.grade != "D"

    @property
    def human_label(self) -> str:
        return {
            "A": "信号饱满，可信度高",
            "B": "信号正常",
            "C": "信号偏弱，结果可能受影响",
            "D": "极可能 Demucs 分离失败，结果不可信",
        }[self.grade]

    # deprecated aliases for JSON schema compat
    @property
    def env_label(self) -> str:
        return self.human_label

    @property
    def env_confidence(self) -> float:
        # 简单映射：grade A=0.85, B=0.7, C=0.5, D=0.3
        return {"A": 0.85, "B": 0.7, "C": 0.5, "D": 0.3}[self.grade]


# ---------------------------------------------------------------------------
# 核心：质量评估 + trim
# ---------------------------------------------------------------------------
def assess_and_trim(
    y: np.ndarray,
    sr: int,
    *,
    stem_kind: str | None = None,
    frame_length: int = 2048,
    hop_length: int = 512,
    min_kept_s: float = 15.0,
    max_trim_ratio: float = 0.40,
) -> tuple[np.ndarray, RecordingQuality]:
    """对一段音频做质量评估 + 开头结尾 trim。

    参数
    -------
    y : np.ndarray
        单声道波形
    sr : int
        采样率
    stem_kind : str | None
        "guitar" / "bass" / "drums" / "vocals" / "piano" / "other" / None
        用于 stem-conditional 的 grade 判定阈值。
    min_kept_s / max_trim_ratio : float
        trim 安全边界。
    """
    assert librosa is not None

    duration_s = len(y) / sr
    stem = stem_kind or "generic"
    norm, upper, fail_thresh = _STEM_RMS_THRESHOLDS.get(stem, _STEM_RMS_THRESHOLDS["generic"])

    # --- Step 1: 短窗 RMS dB ---
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    rms_db = librosa.amplitude_to_db(rms, ref=1.0)
    rms_db = np.where(np.isfinite(rms_db), rms_db, -100.0)

    n = len(rms_db)
    frame_sec = hop_length / sr
    overall_median_db = float(np.median(rms_db))

    # --- Step 2: 头/尾 trim（相对门限，对静音 stem 安全）---
    silence_db = overall_median_db - 18.0
    silence_mask = rms_db < silence_db

    head_keep_from = 0
    for i in range(n):
        if not silence_mask[i]:
            head_keep_from = i
            break
    if head_keep_from * frame_sec < 2.0:
        head_keep_from = 0

    tail_keep_to = n
    for i in range(n - 1, -1, -1):
        if not silence_mask[i]:
            tail_keep_to = i + 1
            break
    if (n - tail_keep_to) * frame_sec < 2.0:
        tail_keep_to = n

    max_trim_frames = int(n * max_trim_ratio)
    total_trim = head_keep_from + (n - tail_keep_to)
    if total_trim > max_trim_frames:
        scale = max_trim_frames / max(total_trim, 1)
        head_keep_from = int(head_keep_from * scale)
        tail_keep_to = n - int((n - tail_keep_to) * scale)

    kept_frames = max(tail_keep_to - head_keep_from, 1)
    kept_sec = kept_frames * frame_sec
    if kept_sec < min_kept_s:
        head_keep_from = 0
        tail_keep_to = n
        kept_sec = duration_s

    # --- Step 3: trim 后波形 ---
    start_sample = int(head_keep_from * hop_length)
    end_sample = int(tail_keep_to * hop_length)
    start_sample = min(start_sample, len(y) - 1)
    end_sample = max(end_sample, start_sample + 1)
    y_trimmed = y[start_sample:end_sample]

    # --- Step 4: 中段 RMS 特征 ---
    body_rms_db = rms_db[head_keep_from:tail_keep_to]
    if len(body_rms_db) < 5:
        body_rms_db = rms_db

    q_med = float(np.median(body_rms_db))
    q_p10 = float(np.percentile(body_rms_db, 10))
    q_p90 = float(np.percentile(body_rms_db, 90))
    dyn_range = q_p90 - q_p10
    headroom_db = float(-q_p90)

    # --- Step 5: 频域特征 ---
    try:
        S = np.abs(librosa.stft(y_trimmed, n_fft=2048, hop_length=hop_length))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        low_mask = freqs < 500
        low_ratio = float(S[low_mask, :].sum() / max(S.sum(), 1e-10))
    except Exception:
        low_ratio = 0.5

    try:
        centroid = librosa.feature.spectral_centroid(y=y_trimmed, sr=sr)[:, 0]
        centroid_med = float(np.median(centroid))
    except Exception:
        centroid_med = 3000.0

    # --- Step 6: grade 判定（stem-conditional）---
    grade = _compute_grade(q_med, low_ratio, stem, norm, upper, fail_thresh)

    # --- Step 7: 说话帧比例 ---
    speech_ratio = _estimate_speech_ratio(y_trimmed, sr, frame_length, hop_length)

    quality = RecordingQuality(
        duration_s=duration_s,
        kept_s=kept_sec,
        trimmed_head_s=head_keep_from * frame_sec,
        trimmed_tail_s=(n - tail_keep_to) * frame_sec,
        rms_db_median=q_med,
        rms_db_p90=q_p90,
        rms_db_p10=q_p10,
        dyn_range_db=dyn_range,
        low_energy_ratio=low_ratio,
        spectral_centroid_hz=centroid_med,
        headroom_db=headroom_db,
        speech_ratio=speech_ratio,
        stem_kind=stem,
        grade=grade,
        env_type="signal",  # deprecated: kept for JSON schema compat
    )
    return y_trimmed, quality


def _compute_grade(
    med_rms: float,
    low_ratio: float,
    stem: str,
    norm_lower: float,
    norm_upper: float,
    fail_thresh: float,
) -> str:
    """stem-conditional grade 判定。

    优先级：fail_thresh → norm_lower → 糊墙惩罚 → A/B 分配。
    """
    # D：信号低于分离失败阈值
    if med_rms < fail_thresh:
        return "D"

    # C：低于正常下限（信号偏弱）或 严重糊墙
    if med_rms < norm_lower:
        return "C"
    if low_ratio > 0.75:
        return "C"

    # A vs B：用 med_rms 接近 norm_upper 的程度 + 低频占比区分
    # 录音笔饱满（med 高 + low 适中）→ A
    # 手机外录（med 中等 + low 高）→ B
    if med_rms > (norm_lower + norm_upper) / 2:
        # med 在上半区 → 有资格拿 A，再看 low_ratio
        if low_ratio < 0.60:
            return "A"
        return "B"
    else:
        # med 在下半区 → B
        return "B"


def _estimate_speech_ratio(
    y: np.ndarray,
    sr: int,
    frame_length: int,
    hop_length: int,
) -> float:
    try:
        flatness = librosa.feature.spectral_flatness(
            y=y, n_fft=frame_length, hop_length=hop_length
        )[0]
        rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
        rms_db = librosa.amplitude_to_db(rms, ref=1.0)
        med_db = float(np.median(rms_db))
        is_speech = (flatness > 0.30) & (rms_db > med_db - 6.0) & np.isfinite(flatness)
        return min(float(np.mean(is_speech)), 0.50)
    except Exception:
        return 0.0


def adaptive_strategy(quality: RecordingQuality) -> dict:
    """根据 quality 返回下游 pipeline 的微调参数（保守，<=3dB）。"""
    out: dict = {}
    if quality.grade == "D":
        # 分离失败的 stem 不用太纠结——我们还是跑分析但可以更激进
        out["onset_ref_offset"] = -2.0
    elif quality.grade == "C" and quality.low_energy_ratio > 0.75:
        out["beat_tightness_boost"] = 0.1
    return out
