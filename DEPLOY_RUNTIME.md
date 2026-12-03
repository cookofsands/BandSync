# BandSync v0.9.0 运行时包 —— 部署说明

## 0. 冻结的边界（请先读完这一节）

这是一份为 **Windows 10 / 11 × 64 位** × **CPU（原生）/ NVIDIA GPU（可选）/ AMD GPU（可选，需额外装 ZLUDA）** 准备的离线运行时包。
压缩包内已包含：

| 组件 | 是否随包带 | 说明 |
|---|---|---|
| Python 解释器 + 所有 pip 依赖（FastAPI, librosa, scipy, numpy, SQLAlchemy…） | ✅ | 已装进 `.venv/`，解压即用 |
| 前端 React + Vite 已预构建的静态资源 | ✅ | `frontend/dist/` |
| SQLite 数据库 + 基础数据目录 | ❌ | 自动创建 |
| **PyTorch（Demucs 分离）** | ❌ | ~1.5 GB，请自行 `pip install torch` |
| **Demucs 模型权重 HTDemucs4_6stems.th** | ❌ | ~1 GB，请自行下载 |
| **ZLUDA AMD shim** | ❌ | AMD 用户需单独安装 |
| **Ollama（本地 LLM）** | ❌ | 可选，想开启 LLM 报告才需要 |

**随包带 ≠ 所有功能开箱即用。** 基础分析（onset 节奏偏差 / KS 调性 / Chroma 音准 / distortion guitar 自适应浓度阈值）**解压双击就能跑**；Demucs 混音一键分离、LLM 报告、AMD GPU 加速**需要额外装组件**，下文分别说明。

---

## 1. 解压位置（硬约束）

压缩包必须解压到 **下面这条路径**：

```
C:\Users\<任意用户名>\Desktop\acadamy\received_changeset_rec1\BandSync
```

**不能改盘符，不能改父目录名，不能改层级**。原因：`.venv\Scripts\activate.bat` 里有硬编码的激活路径 shim；.venv 复制到其他位置会导致 `start_backend.bat` 失败。

如果这个路径对您不合适，**请改用源码包 A（`BandSync-v0.9.0-source.zip`）**，解压到任意位置后运行 `.\scripts\SETUP_PROJECT.py --dev` 重建 venv。

---

## 2. 快速启动（基础分析，零额外依赖）

```powershell
# 1) 验证 venv：确认核心依赖能 import
.\check_env.bat

# 2) 启动后端（浏览器会自动打开）
.\start_backend.bat

# 3) 浏览器打开
#    http://127.0.0.1:8000
```

启动成功的标志：后端终端显示 `Uvicorn running on http://127.0.0.1:8000`；浏览器 Dashboard 顶栏健康状态显示"离线分析引擎就绪 · LLM 未配置"。

### 怎么用

1. 打开顶部 "上传" 面板，选择 **多轨 WAV**（鼓 / 贝斯 / 吉他 / 人声 / 钢琴 等各自单独导出的 WAV 文件）
2. 勾选"开始分析"，等后端跑完（8–15 秒）
3. 右侧 Dashboard 会显示：
   - 节奏偏差图（哪一段谁飘了）
   - 音准热力图（哪段失准）
   - KS 调性识别 + natural minor 7 分类
   - 综合评分 + 中文总结（模板生成，无 LLM）

### 常见问题

| 症状 | 原因 | 解决 |
|---|---|---|
| `.\start_backend.bat` 一闪而过 | venv 激活路径 shim 损坏（通常是解压路径不对） | 看第 1 节，确认路径完全一致 |
| 浏览器打不开 127.0.0.1:8000 | 8000 端口被占用 | 改 `start_backend.bat` 里的 `--port 8001`，对应浏览器打开 8001 |
| 上传 WAV 后一直 "processing" 不结束 | librosa 首次运行在做 numba JIT 编译（冷启动预热） | 等 10 秒，第二次再分析就是热路径 |
| `.env` 不存在 | 首次启动会自动从 `.env.example` 复制一份 | 正常，改配置就编辑 `.env` |

---

## 3. 开启"混音一键分离"（Demucs HTDemucs4_6stems）

这个功能需要 PyTorch + 模型权重，加起来 **~2.5 GB**，不随包带。按下面的步骤装：

### 3a. 安装 PyTorch

二选一：

```powershell
# 选项 A：CPU-only（所有机器可用，体积最小）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 选项 B：NVIDIA GPU 加速（需要 NVIDIA 显卡驱动 + CUDA 12.1 或更新）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3b. 下载模型权重

从 BandSync 仓库的 Release 页面或 MSST-WebUI 项目下载 `HTDemucs4_6stems.th`（约 1 GB），放到：

```
vendor\msst\data\pretrain\multi_stem_models\HTDemucs4_6stems.th
```

### 3c. 启用

编辑 `.env`（没有就启动一次后端自动从 `.env.example` 复制）：

```env
BANDSYNC_DEMUCS_ENABLED=true
```

### 3d. 可选：AMD GPU 加速

AMD 显卡用户需要 **ZLUDA**（一个把 CUDA 调用重定向到 AMD 设备的 shim）。安装方法（简化版）：

```powershell
# 1) 确认 AMD 驱动已更新到 Adrenalin 25.7.2+（ZLUDA 最低要求）
# 2) 装 ZLUDA（从 https://github.com/vosen/ZLUDA/releases 下载）
#    把 .pyd / .dll 全部解压到 vendor\msst\zluda\
# 3) 当前 shell 里设（否则 CrossTransformer 可能跑崩）
$env:AMD_SERIALIZE_KERNEL="3"
# 4) 再启动后端
.\start_backend.bat
```

### 3e. 启用后的使用方式

前端 "上传" 面板 mono tab 下会多出一个 "**一键分离 + 分析**" 按钮——扔一个完整混音 WAV 进去，后端先用 Demucs 拆 6 轨，再自动排队分析。分离产物（6 个 stem WAV）落在 `data/separations/<session_id>/`，Dashboard 里有一个 "SEPARATED STEMS" 区块能点听。

---

## 4. 开启"LLM 报告"（可选，推荐）

基础分析自带中文模板报告；LLM 报告能生成更自然的评语 + 综合评分徽章 + 结构化的 "亮点/问题/分轨点评"。本项目支持 **三层 fallback**：Ollama 本地 → 远程 API → 模板回落。推荐装 Ollama（免费、离线、qwen2.5:1.5B-instruct 中文好）。

### 4a. 安装 Ollama

Windows 官方下载：<https://ollama.com/download/windows>

```powershell
ollama pull qwen2.5:1.5b-instruct        # ~900 MB，中文指令跟随好
ollama serve                              # 默认监听 127.0.0.1:11434
```

### 4b. 启用

编辑 `.env`：

```env
BANDSYNC_LLM_ENABLED=true
BANDSYNC_LLM_MODE=auto
BANDSYNC_LLM_OLLAMA_HOST=http://127.0.0.1:11434
BANDSYNC_LLM_OLLAMA_MODEL=qwen2.5:1.5b-instruct

# 可选：同时配远程 API 作为后备（auto 模式会 Ollama 先试，挂了就走远程）
# BANDSYNC_LLM_BASE_URL=https://api.deepseek.com/v1
# BANDSYNC_LLM_API_KEY=sk-xxxx
# BANDSYNC_LLM_MODEL=deepseek-chat
```

### 4c. 使用

Dashboard 报告区有一个 "**可选 LLM 润色**" 按钮——点一下，后端走 SSE 流式生成，边生成边打出来；任何 LLM 调用失败都会自动回落模板报告（**永远不会让你看到错误界面**）。

---

## 5. 可配置项速查表

| 位置 | 变量名 | 默认 | 改什么 |
|---|---|---|---|
| `.env` | `BANDSYNC_DEMUCS_ENABLED` | `false` | `true` 开启混音分离 |
| `.env` | `BANDSYNC_LLM_ENABLED` | `false` | `true` 开启 LLM 报告 |
| `.env` | `BANDSYNC_LLM_MODE` | `auto` | `ollama` / `remote` / `auto` |
| `.env` | `BANDSYNC_LLM_OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama 监听地址 |
| `.env` | `BANDSYNC_LLM_OLLAMA_MODEL` | `qwen2.5:1.5b-instruct` | 换其他模型（如 qwen2.5:0.5b / llama3.2:3b）|
| `start_backend.bat` | `--port 8000` | `8000` | 改端口避免冲突 |
| `start_backend.bat` | `BANDSYNC_DATA_DIR` | `%cd%\data` | 数据目录（SQLite DB + session 音轨）|

---

## 6. 目录结构

```
BandSync/
├── .venv/                     # Python 3.13 运行时（随包带）
├── frontend/dist/             # 预构建前端（随包带）
├── vendor/msst/               # Demucs 模型代码 + config + DLL bridge
├── start_backend.bat          # 启动入口
├── check_env.bat              # 环境自检
├── .env.example               # 配置模板
├── README.md                  # 项目介绍
└── DEPLOY_RUNTIME.md          # 本文件
```

---

## 7. 已知限制

1. **venv 路径硬编码**：不能换盘符或父目录名。这是 Windows venv 的设计决定，不是 bug。
2. **首次运行会慢 10 秒**：librosa 的 numba JIT 会在首次 import 时编译，代码里已经加了 lifespan 预热——但如果是刚解压出来第一次启动，还是会吃一次冷启动。之后就是热路径（< 0.5s 分析）。
3. **Demucs 分离速度**：CPU 下 10 分钟混音分离约 60-90 秒；NVIDIA CUDA 下 15-30 秒；AMD + ZLUDA 下 20-40 秒。
4. **SQLite 单文件**：`data/band_sync.db` 是 SQLite，单机 OK；想多用户并发请换源码包 A + PostgreSQL。

---

## 8. 迁移到另一台机器

```powershell
# 1) 打 zip（在源机 BandSync 根目录）
.\scripts\package_run_env.ps1

# 2) 把 dist\BandSync-v0.9.0-runtime.zip 拷过去

# 3) 目标机解压（路径和源机一致，见第 1 节）

# 4) 跑 check_env.bat 确认 venv OK

# 5) start_backend.bat 启动
```

想改代码 / 升级依赖 / 换 venv 位置？用源码包 A，解压到任意目录，运行 `.\scripts\SETUP_PROJECT.py --dev`。
