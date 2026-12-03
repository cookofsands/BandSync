# BandSync

以鼓为动态时间参考的多轨乐队排练同步分析系统。

BandSync 面向使用 DAW 或数字调音台录制同步分轨的乐队。系统离线提取鼓轨 Beat 与各乐器瞬态，区分“鼓速波动”和“成员相对鼓的同步变化”，定位值得复听的排练窗口。核心分析不依赖 GPU、账号或大模型 API。

## 技术栈

| 层 | 选型 |
|---|---|
| 后端 | Python 3.11 · FastAPI · SQLAlchemy 2.0 · SQLite |
| 音频 | librosa · NumPy · SciPy · soundfile；YIN/pYIN、Chroma CQT、瞬态检测自实现 |
| 前端 | React 18 · TypeScript · Vite |
| 任务 | 进程内后台任务 + 显式状态机（排队/处理/失败/重试），重启自动恢复 |
| 报告 | SSE 流式推送；确定性模板为主，LLM 润色可选可关 |

## 当前范围

第一版严格支持：

- 同一 DAW 时间点导出的 WAV 分轨；
- 必需 Drums 与 Bass，Rhythm Guitar 可选；
- 鼓轨动态 Beat 与局部 BPM；
- 保持时间顺序的一对一共享瞬态匹配；
- 中位偏移、中位绝对偏移、P95、目标/鼓双向覆盖率与数据置信度；
- 4 小节窗口聚合与问题窗口检测；
- 时间轴、分轨片段播放与确定性中文报告；
- 历史会话、失败重试、重新分析、删除和 JSON/文本导出；
- 服务重启后将中断任务标记为可重试失败，避免永久停留在处理中；
- 可选 OpenAI-compatible LLM 报告润色。

**主线不做**：实时分析、艺术表现力评分、责任归属判定、发行版打包。

以下能力以**默认关闭的可选模块**提供，缺任一项都不影响主流程（配置见「可选扩展能力」）：Demucs 6-stems 混音分离；音准与调性统计——只报告音高偏差分布和调性匹配度，不做带参照旋律的错音判定。

当前实现状态、环境阻塞和后续顺序记录在 `docs/项目记忆胶囊.md`。

## 三条分析路径

系统按会话的输入形态分流，三条路径解决的是不同问题，不是三套并列的实验方案：

| 路径 | 输入 | 入口 | 定位 |
|---|---|---|---|
| 多轨 | 同一 DAW 时间点导出的 Drums/Bass/Guitar 分轨 | `analysis/pipeline.py` | 主路径，能给出成员相对鼓的偏移 |
| 单轨 | 一个混音成品 | `analysis/mono_pipeline.py` | 退化路径，只报整体变速与逐拍抖动 |
| 分频段 | 单轨按频段分别分析 | `analysis/multiband_pipeline.py` | 离线批量实验，**不在后端路由中** |

后端由 `_is_mono_session` 判断走哪条：单轨且 instrument 为 `mix` 时走单轨，其余走多轨。

分频段路径只由 `scripts/batch_analyze_mono.py` 调用，用来验证“把混音按频段切开能否改善 bass 与吉他瞬态的分离度”。这个假设目前没有收敛成结论——低频段能量混叠严重时，频段切分会引入新的伪瞬态——所以它没有接进产品接口，保留在脚本层作为对照实验。

## 目录

```text
analysis/             音频校验、Beat/Onset、事件匹配、指标与问题检测
backend/app/          FastAPI、SQLite、后台任务、文件与报告 API
frontend/             Vite + React + TypeScript 仪表盘
configs/              集中式算法阈值
tests/                确定性算法单元测试
scripts/              无版权合成演示音频生成器
data/sessions/        本地 Session 音频（默认不纳入版本控制）
```

## 本地开发

要求 Python 3.11+ 与 Node.js 20+。

如果项目来自源码归档或 ChirpLink 音频恢复，可运行 `python SETUP_PROJECT.py --dev` 重建 Python 环境；npm Registry 可用时加 `--with-frontend` 自动安装前端依赖。

### 后端

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
uvicorn backend.app.main:app --reload
```

API 默认位于 `http://127.0.0.1:8000`，交互文档位于 `/docs`。

### 前端

```powershell
Set-Location frontend
npm install
npm run dev
```

前端默认位于 `http://localhost:5173`，开发服务器会把 `/api` 代理到后端。

## 无版权演示数据

```powershell
python scripts/generate_demo_audio.py
python scripts/analyze_demo.py
```

脚本生成 32 秒同步分轨（120 BPM、44.1kHz），内置三处已知条件，可用于验证问题窗口能否恢复已知扰动：

| 轨 | 已知条件 |
|---|---|
| Drums | 落在拍点上（参考基准） |
| Bass | 全程 +18ms，20–28 秒区间 +72ms |
| Guitar | 全程 −22ms（故意抢拍） |

当前端到端结果：

| 项 | 注入 | 输出 | 误差 |
|---|---|---|---|
| Bass 全局中位偏移 | +18ms | +23.22ms | 5.22ms |
| Bass 局部 P95 绝对偏移 | +72ms | 69.66ms | 2.34ms |
| Guitar 全局中位偏移 | −22ms | −23.22ms | 1.22ms |

三处误差都落在半个 Hop 以内，这是本系统的量化下限，不是调参空间。Hop 为 256 帧，在 22.05kHz 下等于 11.6ms，因此单次测量的步长是 ±5.8ms，不应宣称 1ms 级测量精度。

两个容易被误读的点：

- **69.66ms 是 P95，不是中位数。** 中位数是 23.22ms，因为全局 18ms 基线主导了分布；只有分位数抬起来才能看到局部偏离。
- **问题窗口按 16 拍聚合，宽度约 8 秒**，边界对齐到拍网格而不是对齐到扰动区间。本例扰动在 20–28 秒，窗口报的是 16–24 秒——跨越窗口边界的扰动会被两侧稀释，24–32 秒那个窗口就没达到阈值。窗口是"值得复听的范围"，不是"精确到秒的区间"。

网上的业余乐队排练视频通常只有一个混合音轨，只适合压力测试鼓 Beat 与局部 Tempo，对 Bass/Guitar 相对鼓的同步结论没有足够证据。具有使用权的本地素材可转换为 WAV 后放在 `data/external/`，该目录默认不进入版本控制：

```powershell
python scripts/inspect_reference_audio.py data/external/rehearsal.wav
```

该命令只生成 Reference-only Tempo 检查结果；完整同步分析仍应优先使用同一 DAW 导出的分轨。

## 真实数据验证（MUSDB18-HQ）

演示数据只能证明链路通，证明不了精度。精度用 MUSDB18-HQ test 集（50 首真实多轨录音，44.1kHz 无损）做受控扰动测量——真值不依赖人工标注，而是把 Bass 轨整体平移已知毫秒数，再看系统能否还原那个数。真值由实验者注入，样本级精确、可复现。

```powershell
python scripts/validate_offset_recovery.py --dataset D:\datasets\MUSDB18-HQ --levels 10 20 30 40 50
```

数据集 md5 与 Zenodo 公布值一致（`12d4f2ec…`），确保不是被重编码过的副本——重编码会引入几十毫秒的编解码延迟，直接淹掉被测的量。

结果：49 首有效曲目，±10–40ms 共 8 档、388 个样本。

| 指标 | 数值 |
|---|---|
| 偏移**变化量**恢复误差 中位绝对 | 5.17 ms |
| 同上 P95 | 16.78 ms |
| 落在一个 Hop（11.61ms）以内的样本 | 91.2% |
| 零注入时的系统固有偏置 中位 | +11.61 ms |
| 该偏置的四分位距 | 0 ~ +23.22 ms |

两点必须说清楚，否则数字会被误读：

**1. 绝对偏移存在曲目相关的系统偏置。** 不注入任何偏移时，系统仍报出中位 +11.6ms 的“贝斯偏晚”。来源是频谱通量的峰值落点：鼓是宽带瞬态，低频贝斯的能量上升更慢，检测点晚约一帧，而 `backtrack` 又会把另一些音色的起音提前一帧。该偏置在单曲内稳定、在曲目之间从 0 到两帧不等，所以不能用常数扣掉。结论是——**相对变化可信到 5ms 量级，绝对偏移只可信到 ±12ms 量级**，系统不宣称更好的绝对精度。

**2. 有效量程约 ±40ms。** 注入 ±50ms 时尾部误差涨到 100ms 以上：真实鼓轨会把 kick / snare / hi-hat 拆成上千个瞬态，偏移一大就会与相邻的 hi-hat 配上。这是匹配窗（±120ms）与瞬态密度共同决定的错配，不是随机噪声。**超出量程时应当报“无法确定”，而不是给一个好看的数。**

两个设计上的取舍也一并记录：

- 验证基线用的是鼓的**瞬态**而非拍点，与产品内部的匹配参考保持一致，否则验的就不是同一条链路。
- 覆盖率不足的样本（目标轨覆盖 < 20% 或匹配数过低）不计入统计，避免少数几乎没有匹配事件的曲目把 P95 拉爆。50 首里有 6 个样本因此被排除。

## 测试与检查

```powershell
pytest
ruff check .
Set-Location frontend
npm run typecheck
npm run build
```

核心单元测试覆盖一对一事件匹配、毫秒偏移、覆盖率、Tempo 指标、阈值校验与确定性报告。真实可用性仍需要同步多轨排练录音和人工试听标注验证。

## API 流程

1. `POST /api/sessions`：上传名称、Drums、Bass 和可选 Guitar；
2. `POST /api/sessions/{id}/analyze`：提交离线后台分析；
3. `GET /api/sessions/{id}`：轮询 `pending/processing/completed/failed`；
4. `GET /api/sessions/{id}/analysis`：获取结构化指标、曲线和窗口；
5. `GET /api/sessions/{id}/tracks/{instrument}/audio`：播放本地分轨；
6. `POST /api/sessions/{id}/report`：生成规则报告或可选 LLM 报告；
7. `GET /api/sessions/{id}/reports`：读取报告历史；
8. `DELETE /api/sessions/{id}`：删除非运行中的会话及本地音轨。

同一会话在 `pending/processing` 状态下不能重复提交或删除。重新分析会先清理旧分析结果和旧报告，避免把陈旧结果误认为新结果。当前后台任务运行在单个 FastAPI 进程内，不是分布式队列；应用重启后，未完成任务会进入 `failed` 并允许用户从界面重新分析。

## 可选 LLM

默认 `BANDSYNC_LLM_ENABLED=false`，不配置 API 也能使用全部核心功能。若要启用兼容 OpenAI Chat Completions 的供应商，配置：

```dotenv
BANDSYNC_LLM_ENABLED=true
BANDSYNC_LLM_BASE_URL=https://your-provider.example/v1
BANDSYNC_LLM_API_KEY=replace-me
BANDSYNC_LLM_MODEL=replace-me
```

音频永远不会发送给 LLM。模型只接收全局指标、最多五个问题窗口和数据质量提示；请求失败会自动退回确定性模板报告。

## 分析边界

- 鼓是乐队内部动态参考，不是外部“正确答案”；
- 鼓速曲线只能说明稳定性或变化，不能证明鼓手演奏错误；
- 轨道间结果表示检测到的共享瞬态在时间上的接近程度，不等同于乐谱级正确性；
- 偏移的**绝对**数值含 ≤2 帧的曲目相关系统偏置（低频起音检测滞后），窗口内与窗口间的**相对**变化不受影响；
- 低覆盖率、轨道时长不一致或事件不足时，系统会输出质量警告；
- 目标轨覆盖率与鼓参考覆盖率会分别显示，避免单侧样本造成过度自信；
- 所有问题窗口都应回到对应音频片段进行人工确认。

## 已验证与未验证

已用真实录音闭环验证的：

- Bass 相对鼓的偏移变化恢复：中位绝对误差 5.17ms，P95 16.78ms（49 首、388 样本）
- 端到端链路在 44.1kHz 无损真实素材上不出现解码或重采样引入的额外偏移

尚未验证、不要当成已成立的能力：

- 50ms 容忍范围内的 Onset Precision / Recall / F1（需要 beat/onset 标注，MUSDB18 不提供）
- Guitar 与其他轨道的验证（数据集只有 `other`，吉他与钢琴、合成器混在一起，无法单独取真值）
- 手机单声道混音、Demucs 分离后音频上的精度——分离本身的伪影会污染时序
- 已知异常窗口的命中率（需要人工标注“哪一段真的不合拍”，与注入偏移不是一回事）

下一轮若要扩展，优先级依次是：Guitar 真值获取、分离音频上的精度衰减量化、异常窗口命中率。

## 可选扩展能力（默认关闭）

BandSync 把 Demucs 6-stems 分离、ZLUDA AMD 支持、Ollama 本地 LLM 报告
都做成了可选模块——缺哪一个都不影响基础分析。想打开时按需配置即可。

### 混音一键分离（Demucs HTDemucs4_6stems.th）

后端已经把模型、配置、ZLUDA shim、PyTorch DLL 全部裁剪到 `vendor/msst/`。
需要做的只是在 `.env` 里打开：

```env
BANDSYNC_DEMUCS_ENABLED=true
BANDSYNC_DEMUCS_MODEL_PATH=vendor/msst/data/pretrain/multi_stem_models/HTDemucs4_6stems.th
BANDSYNC_DEMUCS_CONFIG_PATH=vendor/msst/configs/HTDemucs4_6stems.th.yaml
BANDSYNC_DEMUCS_ZLUDA_HOME=vendor/msst/zluda
```

- **NVIDIA 卡**：无需额外操作，PyTorch 原生走 CUDA。
- **AMD 卡**：ZLUDA shim 会把 `cuda:0` 请求重定向到 AMD 设备；Windows 下如果第一次
  跑 Demucs 看到 `WinError 126`，在当前 shell 里先设
  `$env:AMD_SERIALIZE_KERNEL="3"` 再启动后端。
- **纯 CPU**：把 `BANDSYNC_DEMUCS_ENABLED=false` 即可；基础分析管道本身跑在 CPU 上。

分离产物落在 `data/separations/<session_id>/`（6 个 stem：drums / bass / guitar /
piano / vocals / other）。Session 删除时会跟着级联清理磁盘。

### 本地 LLM 报告（Ollama）

BandSync 支持 **Ollama 本地模型** / **OpenAI-compatible 远程 API** / **无 LLM（模板回落）**
三种模式，且 LLM 报告在 1.5B 模型上也能稳定结构化输出。

**安装 Ollama（Windows）**：去 <https://ollama.com/download/windows> 下载，装完：

```powershell
ollama pull qwen2.5:1.5b-instruct          # ~900 MB，中文指令跟随好
ollama serve                               # 默认监听 127.0.0.1:11434
```

**.env 配置**：

```env
BANDSYNC_LLM_ENABLED=true
BANDSYNC_LLM_MODE=auto                     # ollama | remote | auto
BANDSYNC_LLM_OLLAMA_HOST=http://127.0.0.1:11434
BANDSYNC_LLM_OLLAMA_MODEL=qwen2.5:1.5b-instruct
# 如果想同时配远程 API 作为后备：
# BANDSYNC_LLM_BASE_URL=https://api.deepseek.com/v1
# BANDSYNC_LLM_API_KEY=sk-xxxx
# BANDSYNC_LLM_MODEL=deepseek-chat
```

**SSE 流式生成**：前端点"可选 LLM 润色"按钮后会边生成边打出来；后端失败时
自动回落模板报告（**永远不会让用户看到"生成失败"的错误界面**）。API：

| 端点 | 含义 |
|---|---|
| `POST /api/sessions/{id}/report?prefer_llm=true` | 一次性（阻塞）生成 |
| `GET /api/sessions/{id}/report/stream?prefer_llm=true` | SSE 流式：start / token / done / error 四种事件 |

### 其他

- **指纹缓存**：分析结果自动用 session 音轨 mtime + config 做 SHA256 指纹，
  **输入和配置都没变化时直接跳过 DSP**（实测 10 分钟混音第二次跑从 0.49s 降到
  0.017s，29× 加速）。想强制重新分析：
  `POST /api/sessions/{id}/analyze?force=true`。
- **冷启动预热**：后端启动时 lifespan 里会主动跑一遍 dummy onset，让
  librosa / numba 的 JIT 编译在启动阶段吃掉，用户第一次点分析直接进热路径。
- **健康检查**：`GET /api/health` 返回 Demucs 模型名、6-stems、磁盘占用、
  已分离 session 数、LLM 后端形态（ollama / remote / ollama+remote / disabled）。
  前端顶栏每 10 秒轮询，把这些信息全部渲染出来，一眼看清当前部署状态。
