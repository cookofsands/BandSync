# scripts/run_demo_analysis.py
# 调用已启动的后端（http://127.0.0.1:8000），上传 demo 合成音频，跑分析，输出结构化报告

import time, json, sys
from pathlib import Path
import httpx

API = "http://127.0.0.1:8000/api"
DATA = Path(__file__).resolve().parent.parent / "data" / "demo-input"

client = httpx.Client(timeout=120.0)

# --- 1. health ---
r = client.get(f"{API}/health")
health = r.json()
print(f"[health] {health.get('status')}  llm={health.get('llm_backend')}  demucs={health.get('demucs_enabled')}")

# --- 2. 创建 session（FastAPI Form: name + drums/bass/guitar/vocals/... 单轨）---
name = "demo-4track-synth-20260904"
files = {
    "drums":  (DATA / "drums.wav").open("rb"),
    "bass":   (DATA / "bass.wav").open("rb"),
    "guitar": (DATA / "guitar.wav").open("rb"),
    "vocals": (DATA / "vocal.wav").open("rb"),
}

try:
    r = client.post(
        f"{API}/sessions",
        data={"name": name},
        files=files,
    )
finally:
    for fh in files.values():
        fh.close()

if r.status_code >= 400:
    print(f"[create] HTTP {r.status_code}: {r.text[:500]}")
    sys.exit(1)

session = r.json()
sid = session["id"]
print(f"[create] session_id = {sid}  name={session.get('name')}  status={session['status']}")

# --- 3. enqueue 分析 ---
r = client.post(f"{API}/sessions/{sid}/analyze")
print(f"[enqueue] {r.status_code}  {r.json()}")

# --- 4. 轮询等完成 ---
for i in range(60):
    time.sleep(1)
    r = client.get(f"{API}/sessions/{sid}")
    cur = r.json()
    st = cur["status"]
    print(f"  [{i+1:02d}s] {st}")
    if st in ("completed", "failed"):
        break

if cur["status"] != "completed":
    print(f"[final] status={cur['status']}, err={cur.get('error_message','')}")
    print(json.dumps(cur, indent=2, ensure_ascii=False)[:800])
    sys.exit(1)

# --- 5. 拉 analysis ---
r = client.get(f"{API}/sessions/{sid}/analysis")
analysis = r.json()

print("\n" + "=" * 64)
print("DEMO ANALYSIS RESULT  BandSync · 4-track synthetic (30s @ 44.1kHz)")
print("=" * 64)

summary = analysis.get("summary", {})

# 顶层 key / BPM / reliability
print(f"\n[overall]")
print(f"  key            : {summary.get('detected_key', '?')}  (conf={summary.get('key_confidence','?')})")
print(f"  scale          : {summary.get('scale_type', '?')}")
print(f"  bpm            : {summary.get('dominant_bpm', '?')}")
print(f"  track_ratio    : {summary.get('multi_track_ratio', '?')}")
print(f"  duration       : {summary.get('duration_sec', '?')}s")

print(f"\n[per track metrics]")
header = f"  {'track':7} {'offset':>7} {'jitter':>8} {'pitch%':>7} {'rel.':>6} {'concr':>8} {'beat_gap':>8}"
print(header)
print("  " + "-" * (len(header) - 2))
for tr in summary.get("tracks", []):
    inst = tr.get("instrument", "?")
    m = tr.get("metrics", {})
    print(
        f"  {inst:7} "
        f"{m.get('offset_ms','?'):>7} "
        f"{m.get('jitter_std_ms','?'):>8} "
        f"{m.get('pitch_accuracy','?'):>7} "
        f"{m.get('drums_reliable','?'):>6} "
        f"{m.get('pitch_concentration','?'):>8} "
        f"{m.get('beat_interval_gap','?'):>8}"
    )

print(f"\n[problem windows] (intentionally injected 12-16s drums offset)")
pws = analysis.get("problem_windows", [])
if not pws:
    print("  (none detected — offset too mild or evidence_factor suppressed. try larger shift)")
for pw in pws:
    print(
        f"  [{pw.get('severity','?'):7}]  "
        f"{pw.get('start_sec','?'):>5}s → {pw.get('end_sec','?'):>5}s  "
        f"cat={pw.get('category','?')}  "
        f"score={pw.get('score','?')}  "
        f"eff={pw.get('effective_score','?')}  "
        f"conf={pw.get('evidence_confidence','?')}"
    )

print(f"\n[score breakdown]")
for cat, val in summary.get("scores", {}).items():
    print(f"  {cat:16}: {val}")

print(f"\n[template report preview] (first 500 chars)")
report = analysis.get("template_report", "")
print(f"  {report[:500]}")

client.close()
print("\n✔ done.")
