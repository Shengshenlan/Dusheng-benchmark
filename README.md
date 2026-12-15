# Dusheng-benchmark (赌圣基准)

**Dusheng-benchmark** 是一个专门用于评测 **Omni 原生全模态模型** 通过**视频输入（含画面与音频）预测骰子点数**能力的基准仓库。

> **Core Policy — Omni Models Only**  
> 本基准**仅评测 Omni 全模态模型**（原生同时支持 `video` + `audio` + `text` 联合理解的模型）。纯文本模型、仅视觉 VLM（无法原生处理视频音轨）以及通过外挂 ASR/拼接管线模拟多模态的方案**不纳入评测范围**。

---

## 为什么做 Dusheng-benchmark？

在摇骰子 / 掷骰子场景中（灵感来自电影《赌圣》的听骰辨点），仅凭静态帧往往不足以判断结果——尤其是当骰盅遮挡、画面在开蛊前截断或存在高速旋转时，模型需要**同时结合视频运动轨迹（视觉）与骰子碰撞/滚动声（听觉）**来做物理与跨模态推理。

Dusheng-benchmark 聚焦这一极具区分度的真实物理任务：
- **输入（Input）**：一段掷骰子/摇骰盅视频（`.mp4` / `.mov` / `.webm`，包含音轨与画面，通常在最终揭晓点数前截断）。
- **任务（Task）**：预测单颗骰子点数（`1–6`）或多颗骰子组合及总点数（如 3 颗骰子 `faces: [2, 4, 6], total: 12`）。
- **评测对象（Models）**：**仅限 Omni 模型**（如 Gemini 2.5 Pro/Flash、Qwen2.5-Omni、Qwen-Omni-Turbo、Qwen3-Omni、MiniCPM-o 等）。
- **统计检验（Statistical Rigor）**：内置相对随机猜测基准（如单骰 `1/6 ≈ 16.67%`）的单侧精确二项检验（exact binomial `p_vs_chance`），避免小样本下把随机猜中误判为真实能力。

---

## 仓库结构

```text
Dusheng-benchmark/
├── configs/
│   └── omni_models.json          # 已认证 Omni 模型注册表（强制校验 video+audio）
├── data/
│   ├── manifest.example.jsonl    # 数据集清单示例（单骰 & 多骰）
│   └── videos/                   # 放置评测视频文件（默认被 .gitignore 忽略大文件）
├── results/                      # 评测输出（逐样本预测 JSONL & 汇总报告 JSON）
├── src/dusheng_bench/
│   ├── schema.py                 # 数据集与 Omni 模型 Schema 校验
│   ├── registry.py               # Omni-Only 模型准入控制
│   ├── prompts.py                # 标准化提示词与点数解析器
│   ├── adapters.py               # Omni 模型适配器（Gemini / OpenAI-Compatible / Mock）
│   ├── metrics.py                # 准确率、MAE、随机基线与二项检验 p-value
│   └── runner.py                 # CLI 评测与打分入口
├── tests/
│   └── test_benchmark.py         # 单元测试
├── pyproject.toml
└── README.md
```

---

## 数据集格式（Video Manifest）

每条样本占 `manifest.jsonl` 中的一行：

```json
{
  "id": "roll_0001",
  "video_path": "videos/roll_0001.mp4",
  "num_dice": 1,
  "ground_truth_faces": [4],
  "ground_truth_total": 4,
  "has_audio": true,
  "cut_before_reveal": true,
  "cut_timestamp_sec": 3.2,
  "scene": "wooden_table",
  "difficulty": "medium",
  "notes": "Single standard 6-sided die rolled on wood; cut right before final settle."
}
```

多颗骰子（如传统三骰摇盅）示例：

```json
{
  "id": "cup_0001",
  "video_path": "videos/cup_0001.mp4",
  "num_dice": 3,
  "ground_truth_faces": [1, 4, 6],
  "ground_truth_total": 11,
  "has_audio": true,
  "cut_before_reveal": true,
  "cut_timestamp_sec": 5.8,
  "scene": "dice_cup",
  "difficulty": "hard",
  "notes": "Three dice shaken in opaque leather cup; audio + hand motion only."
}
```

字段说明：
- `id`: 唯一视频样本 ID。
- `video_path`: 相对于 manifest 所在目录（或绝对路径）的视频文件路径。
- `num_dice`: 骰子数量（正整数，默认 1）。
- `ground_truth_faces`: 真实点数列表，每个值必须在 `1..6` 之间，长度等于 `num_dice`（评分时会排序后比对，顺序无关）。
- `ground_truth_total`: 真实总点数（必须等于 `sum(ground_truth_faces)`）。
- `has_audio`: 视频是否包含有效音轨（建议 `true`，以充分发挥 Omni 模型的音视频联合能力）。
- `cut_before_reveal`: 是否在揭晓结果前截断视频（防泄题标记）。

---

## Omni-Only 准入规则

所有参评模型必须在 [`configs/omni_models.json`](configs/omni_models.json) 中注册，且满足：
1. `"is_omni": true`
2. `"modalities"` 同时包含 `"video"` 与 `"audio"`

尝试在评测器中运行非 Omni 模型（如纯视觉 VLM 或纯文本 LLM）会直接触发 `NonOmniModelError` 并拒绝执行。

当前预置模型配置：

| Model Key | Provider | Modalities | Status |
| :--- | :--- | :--- | :--- |
| `gemini-2.5-pro` | Google Gemini API | `video`, `audio`, `text` | Supported |
| `gemini-2.5-flash` | Google Gemini API | `video`, `audio`, `text` | Supported |
| `qwen-omni-turbo` | DashScope (OpenAI-compatible) | `video`, `audio`, `text` | Supported |
| `qwen3-omni-flash` | DashScope (OpenAI-compatible) | `video`, `audio`, `text` | Supported |
| `qwen2.5-omni-7b` | Local vLLM / OpenAI-compatible | `video`, `audio`, `text` | Supported |
| `minicpm-o-2.6` | Local OpenAI-compatible | `video`, `audio`, `text` | Supported |
| `mock-omni` | Local Dry-Run | `video`, `audio`, `text` | Testing Only |

---

## 快速开始

### 1. 环境准备

要求 Python `>= 3.10`（核心评测框架零外部强制依赖，直接使用标准库即可运行）。

```bash
git clone https://github.com/Shengshenlan/Dusheng-benchmark.git
cd Dusheng-benchmark
pip install -e .
```

也可无需安装，直接通过 `PYTHONPATH=src python -m dusheng_bench.runner ...` 运行。

### 2. 查看可用 Omni 模型

```bash
dusheng-bench list-models
```

### 3. 校验你的视频数据集清单

```bash
dusheng-bench validate-dataset --manifest data/manifest.jsonl --check-files
```

### 4. 运行评测

**使用 Gemini Omni 模型：**

```bash
export GEMINI_API_KEY="your-api-key"
dusheng-bench eval \
  --model gemini-2.5-pro \
  --manifest data/manifest.jsonl \
  --output results/gemini-2.5-pro
```

**使用 Qwen-Omni（DashScope 或本地 vLLM OpenAI 兼容接口）：**

```bash
export DASHSCOPE_API_KEY="your-api-key"
dusheng-bench eval \
  --model qwen-omni-turbo \
  --manifest data/manifest.jsonl \
  --output results/qwen-omni-turbo
```

**本地干跑测试（无需 API Key）：**

```bash
dusheng-bench eval \
  --model mock-omni \
  --manifest data/manifest.example.jsonl \
  --output results/mock-run \
  --allow-missing-videos
```

### 5. 对已有预测结果重新打分

```bash
dusheng-bench score \
  --manifest data/manifest.jsonl \
  --predictions results/gemini-2.5-pro/predictions.jsonl
```

---

## 评测指标

| 指标 | 说明 |
| :--- | :--- |
| `exact_match` | 预测点数集合（排序后）与真实点数完全一致的比例 |
| `sum_accuracy` | 预测总点数与真实总点数一致的比例（单骰时与 `exact_match` 相同） |
| `mae` | 预测总点数与真实总点数的平均绝对误差（越低越好） |
| `valid_rate` | 模型成功输出合规点数格式的比例 |
| `chance_exact_match` | 均匀随机猜测的理论精确匹配率（如 1 骰 `16.67%`） |
| `p_vs_chance` | 单侧精确二项检验 p 值（衡量模型是否显著优于纯随机猜点） |

---

## Leaderboard（待填充）

> 仅接受通过 Omni-Only 校验且使用完整视频+音轨输入的评测结果。

| Rank | Omni Model | #Samples | Exact Match | Sum Acc | MAE | Valid Rate | p vs Chance |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| - | *Coming soon* | - | - | - | - | - | - |

---

## 开发与测试

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## License

MIT License. See [LICENSE](LICENSE).
