# 医学 AI 课程实践 Notebook

本仓库提供五个动手练习：模型与环境（A1）、vLLM 部署与量化（A2）、RAG（B2）、LoRA 微调（B3）、合成数据构建与评估（B4）。B1 暂无 Notebook；仓库不含讲义和 PPT。

示例为教学合成内容，不作为临床依据。请勿输入真实病历或患者身份信息。

| 单元 | 学习内容 | 运行条件 |
| --- | --- | --- |
| A1 | 模型下载、Transformers 推理、CPU/GPU 对比 | 可用 CPU，GPU 更快 |
| A2 | vLLM 离线推理、API、BF16/FP8 对照 | Linux、兼容 CUDA 的 NVIDIA GPU；FP8 需要硬件支持 |
| B2 | 切块、向量检索与 RAG | 检索侧可用 CPU；生成侧需要 A2 服务或兼容端点 |
| B3 | Qwen3-1.7B LoRA 训练、合并与部署 | NVIDIA GPU、训练环境及课程环境中的 vLLM |
| B4 | 数据清洗、切分、训练与评估 | 数据侧可用 CPU；训练和模型比较需要 GPU |

## 运行前准备

仓库可以放在自己的电脑、实验室服务器或云容器；能运行哪些单元取决于操作系统和硬件，而不是机器位于哪里。

| 你的设备 | 建议使用方式 |
| --- | --- |
| Linux 电脑或服务器 + NVIDIA GPU | 参考下面的完整 GPU 流程；先检查驱动、CUDA 和显存是否兼容。 |
| Windows 电脑 + NVIDIA GPU | 可考虑在配置好 GPU 支持的 WSL2 Linux 中使用完整 GPU 流程；本文的 GPU 流程尚未在 WSL2 实测。 |
| macOS、Linux 或 Windows，无可用 NVIDIA GPU | 可先使用 CPU 轻量流程体验 B4 数据处理，也可按下方扩展尝试 A1 和 B2 检索；扩展环境尚未完整验证。 |
| 远程服务器或云容器 | 按目标机器的操作系统和 GPU 选择以上流程；浏览器访问 JupyterLab 时另按下方“远程服务器”说明连接。 |

本文的完整 GPU 命令以 **Linux + NVIDIA GPU** 为目标，不是对其他系统或显卡的通用兼容保证。vLLM 不原生支持 Windows，参见 [vLLM 0.21 GPU 安装说明](https://docs.vllm.ai/en/v0.21.0/getting_started/installation/gpu/)。Notebook 的 GPU 判断和训练流程依赖 CUDA；Apple Silicon 的 GPU 加速未在本项目验证。

准备 Git、Python 及 venv 支持，并确认能访问 GitHub、Python 包仓库和 ModelScope。模型、两套环境和安装缓存可能占用几十 GB，也可能产生云 GPU 费用；请检查个人存储配额和计费。`df -h` 显示的是文件系统容量，不能代替平台配额查询。

只有 CPU 时，B4 数据构建不需要模型或 GPU；A1 的 CPU 推理和 B2 的检索还需要安装各自的模型依赖。完整 GPU 安装命令并非 CPU 专用环境。

## 首次获取与设置

在运行 Notebook 的机器上打开终端。Linux、macOS 和 Windows 的 WSL2 可使用以下 Bash 命令；Windows 原生 PowerShell 用户如只做 B4 数据练习，请直接看下方的 Windows CPU 步骤。首次克隆并进入仓库：

```bash
git clone https://github.com/sjlmg/medical-ai-course-notebooks.git
cd medical-ai-course-notebooks
```

然后在**仓库根目录**执行下列设置。首次安装时要执行；以后新开终端或重启电脑、服务器或容器，也要先进入现有仓库，再执行这一段，**不需要再次克隆或重复安装**。

```bash
export COURSE_ROOT="$PWD"
export COURSE_MODELS_DIR="$COURSE_ROOT/models"
export COURSE_RUNS_DIR="$COURSE_ROOT/runs"
export LLAMAFACTORY_DIR="$COURSE_ROOT/LLaMA-Factory"
export B4_OUT_DIR="$COURSE_ROOT/runs/b4"
export COURSE_VLLM_BIN="$COURSE_ROOT/.venv-course/bin/vllm"
export JUPYTER_DATA_DIR="$COURSE_ROOT/.jupyter"
export XDG_CACHE_HOME="$COURSE_ROOT/.cache"
export HF_HOME="$COURSE_ROOT/.cache/huggingface"
export MODELSCOPE_CACHE="$COURSE_ROOT/.cache/modelscope"
export PIP_CACHE_DIR="$COURSE_ROOT/.cache/pip"
mkdir -p "$COURSE_MODELS_DIR" "$COURSE_RUNS_DIR" "$JUPYTER_DATA_DIR" "$XDG_CACHE_HOME" "$COURSE_ROOT/.tmp"
# vLLM 的 Unix socket 路径有长度限制；短链接指向项目内临时目录。
export COURSE_TMP_LINK="$(mktemp -d /tmp/medical-ai-XXXXXX)"
ln -s "$COURSE_ROOT/.tmp" "$COURSE_TMP_LINK/work"
export TMPDIR="$COURSE_TMP_LINK/work"
```

确认 `printf '%s\n' "$COURSE_ROOT"` 输出的是仓库根目录。每次执行上面的设置会创建一个新的短链接目录；结束该终端启动的全部 Jupyter 和 vLLM 进程后，可以用 `rm -rf "$COURSE_TMP_LINK"` 清理**该次创建的链接目录**。不要清理仍被使用的 `.tmp` 内容。

### 重启机器或新开终端后继续

进入**已有**的仓库目录（把示例路径替换成你的实际路径）：

```bash
cd /你的实际路径/medical-ai-course-notebooks
```

然后重新执行上面的变量设置代码块；不要重复 `git clone` 或已成功完成的安装。接下来按需要激活课程、训练或 CPU 环境。每个独立终端的变量彼此隔离。

### 仅用 CPU 体验 B4 数据构建（可选）

如果暂时只想运行 B4 的数据清洗、切分和核算，可完成上面的克隆与变量设置后，使用下面的轻量环境，跳过接下来的两套 GPU 环境安装：

```bash
python3 -m venv .venv-cpu
. .venv-cpu/bin/activate
python -m pip install jupyterlab ipykernel
python -m ipykernel install --user --name medical-b4-cpu --display-name 'Python (B4 CPU)'
```

然后按下文的 JupyterLab 命令启动：将其中激活 `.venv-course` 的一行改成 `. .venv-cpu/bin/activate`，打开 B4 并选择 **Python (B4 CPU)**。在没有 PyTorch 的环境中，训练和模型推理会跳过；长度统计会使用字符数，不是 token 数。B4 数据代码曾在无 PyTorch 的本机 Python 中验证；这条轻量 Jupyter 安装与界面流程尚未端到端复测。A1/B2 还需另外安装其模型和检索依赖，不属于该轻量环境的验证范围。

### Windows 原生 PowerShell：仅体验 B4 数据构建（可选）

不使用 WSL2 的 Windows 用户可在 PowerShell 中运行以下步骤。该路径不安装 vLLM 或 GPU 训练环境，尚未在 Windows 上实测；如果仓库已经克隆，只需进入已有目录并从创建环境的步骤继续。

```powershell
git clone https://github.com/sjlmg/medical-ai-course-notebooks.git
cd medical-ai-course-notebooks
py -3 -m venv .venv-cpu
.\.venv-cpu\Scripts\Activate.ps1
$env:COURSE_ROOT = (Get-Location).Path
$env:JUPYTER_DATA_DIR = Join-Path $env:COURSE_ROOT '.jupyter'
$env:COURSE_MODELS_DIR = Join-Path $env:COURSE_ROOT 'models'
$env:B4_OUT_DIR = Join-Path $env:COURSE_ROOT 'runs\b4'
python -m pip install jupyterlab ipykernel
python -m ipykernel install --user --name medical-b4-cpu --display-name 'Python (B4 CPU)'
jupyter lab
```

在 JupyterLab 中选择 **Python (B4 CPU)**，打开 B4 Notebook。没有 PyTorch 时，训练与模型推理跳过，长度统计使用字符数。PowerShell 如果拒绝激活脚本，请参照本机 Python/Windows 的虚拟环境说明处理；不要直接关闭系统安全限制。

### 可选：在 CPU 环境尝试 A1 和 B2 检索

如要在上面的 `.venv-cpu` 中进一步尝试 A1 和 B2，若 JupyterLab 已在终端运行，请先停止自己启动的服务，回到终端并确认 `.venv-cpu` 已激活。然后根据操作系统，按 [PyTorch 官方安装页面](https://pytorch.org/get-started/locally/)选择 **CPU** 安装方式；再运行：

```bash
python -m pip install 'transformers==4.57.6' accelerate sentencepiece modelscope sentence-transformers numpy openai
python -m pip check
```

PowerShell 用户同样可在激活 `.venv-cpu` 后执行这两行。启动 JupyterLab 后为 A1/B2 选择 **Python (B4 CPU)** 内核；名称只是标签，额外安装的包属于同一环境。A1 会下载 Qwen3-0.6B，若希望明确使用 CPU，可按其模型加载单元的注释将 `device_map` 改为 `cpu`；B2 检索会下载 embedding 模型。CPU 推理可能较慢。新装依赖后应重启 Jupyter 内核。B2 没有可用生成服务时会跳过生成步骤；若要体验生成，需另行配置兼容端点。此扩展依赖组合及 Windows/macOS 上的运行尚未端到端验证，失败时请记录环境和具体报错。

### 首次安装课程环境

在刚设置变量的终端中执行。vLLM 会安装其依赖的 PyTorch；如驱动或 CUDA 不匹配，应按实际平台调整环境，不要覆盖平台原有 Python。

```bash
python3 -m venv .venv-course
. .venv-course/bin/activate
python -m pip install --upgrade pip
python -m pip install 'vllm==0.21.0' 'transformers==4.57.6' 'xgrammar==0.2.5.post1' modelscope accelerate sentencepiece sentence-transformers numpy pandas openai requests jupyterlab ipykernel
python -m pip check
python -m ipykernel install --user --name medical-course --display-name 'Python (Medical Course)'
```

### 首次安装训练环境

另建环境，避免训练框架和 vLLM 的依赖相互覆盖。命令中的 PyTorch 版本是本次 4090 环境的验证版本；其他平台应按驱动与 PyTorch 的兼容关系调整，并重新检查两套环境和运行结果。

```bash
cd "$COURSE_ROOT"
python3 -m venv .venv-training
. .venv-training/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.15.0'
git clone --branch v0.9.5 --depth 1 https://github.com/hiyouga/LLaMA-Factory.git "$LLAMAFACTORY_DIR"
python -m pip install -e "$LLAMAFACTORY_DIR" 'transformers==4.57.6' modelscope openai pyyaml matplotlib jupyterlab ipykernel
python -m pip check
python -m ipykernel install --user --name medical-training --display-name 'Python (Medical Training)'
```

两个环境的 `pip check` 都应显示没有依赖冲突。如果下载或安装中断，先查看报错和配额；已有 `LLaMA-Factory` 目录时无需重复 `git clone`，应先检查它是否为所需版本。

## 启动 JupyterLab 与选择内核

以下设置必须在**启动 JupyterLab 的终端**里完成；已经运行的 JupyterLab 不会自动获得另一个终端后来设置的变量。如果需要改变变量，请在启动 JupyterLab 前设置，再启动或重启该服务。

默认运行 A2 的 FP8 对照。如果只想先跑基础流程，可在启动 JupyterLab 前设置 `export COURSE_RUN_FP8=0`；它不会下载 A2 的额外 BF16/FP8 对照权重。需要强制检查 B2 的生成端时，设置 `export COURSE_REQUIRE_SERVICE=1`；想让 B3 每次重新训练时，设置 `export COURSE_RETRAIN=1`。未设置时使用 Notebook 默认行为。

在已完成上述变量设置的终端启动：

```bash
cd "$COURSE_ROOT"
. .venv-course/bin/activate
# 8889 仅为示例；如果端口已占用，换一个空闲端口。
if [ "$(id -u)" -eq 0 ]; then
  jupyter lab --no-browser --ip=127.0.0.1 --port=8889 --port-retries=0 --allow-root
else
  jupyter lab --no-browser --ip=127.0.0.1 --port=8889 --port-retries=0
fi
```

**在自己的电脑上运行：**用同一台电脑的浏览器打开启动日志中的本机链接；不用 SSH 转发。在 WSL2 中运行时，需要能从 Windows 浏览器访问 WSL2 的本机端口。

**在远程服务器或云容器运行：**`127.0.0.1` 指远程机器本身，可使用平台支持的安全访问方式。若服务器支持 SSH 端口转发，在**自己电脑的另一个终端**执行下面的示例（替换用户名、服务器地址及 SSH 端口）：

```bash
ssh -N -L 8889:127.0.0.1:8889 -p SSH端口 用户名@服务器地址
```

保持转发连接，在自己电脑的浏览器打开 Jupyter 启动日志中包含 token 的本机链接。若更换 Jupyter 端口，转发的本机端口和远程端口也要相应调整；不要公开分享 token 链接。平台不支持转发时，请使用平台提供的安全访问方式。

上述单独启动 JupyterLab 和 SSH 端口转发的操作尚未在 OpenBayes 新容器中端到端复测。已有的 JupyterLab 服务可能不继承当前终端设置的变量或发现项目内核。若使用已有服务，需要按所用平台的方式确保变量及 `JUPYTER_DATA_DIR` 在**服务启动时**生效；否则请使用上述新启动的服务。只在已有 JupyterLab 的终端里设置变量，不能追溯修改已经启动的服务。

在左侧文件浏览器打开各目录的 `notebook.ipynb`，通过右上角内核名称或 **Kernel → Change Kernel** 选择。只安装了 B4 CPU 环境的用户选择 **Python (B4 CPU)**：

- A1、A2、B2：**Python (Medical Course)**。
- B3、B4：**Python (Medical Training)**。

若找不到内核，确认内核已安装、JupyterLab 启动时的 `JUPYTER_DATA_DIR` 与安装时一致。也可在 Notebook 运行 `import sys, os; print(sys.executable); print(os.getenv('COURSE_MODELS_DIR'))`，核对当前内核的 Python 路径和模型目录。内核或环境变量调整后，重启相应内核并从前面的单元重新运行。

## 按顺序运行并验收

从上到下执行每本 Notebook 的单元。以下是完整 GPU 路径的验收点；出现明确的跳过提示时，不应把对应训练或生成步骤算作通过。

| 顺序 | 做什么 | 检查什么 |
| --- | --- | --- |
| A1 | 下载 Qwen3-0.6B，运行模型推理和 CPU/GPU 对照 | 环境检查能看到设备，推理单元有模型回答；CPU 对照可按需跳过 |
| A2 | 离线推理、启动本机服务、按需做 BF16/FP8 对照 | 离线推理有回答；6.2 节服务就绪后，连接检查显示 `Qwen3-0.6B`，SDK 和 HTTP 请求均有回答 |
| B2 | 对合成语料做切块、检索、阈值标定，再连接 A2 | 检索输出 Hit@1/Hit@3；生成端实际连接服务并返回回答，而非显示端点不可用 |
| B3 | 用合成数据训练 LoRA、比较前后、合并并验证部署 | 训练日志和 adapter 已生成，合并模型的 API 调用返回非空回答 |
| B4 | 清洗数据、分层切分、训练并比较留出集 | 输出 41 → 32 → 24/8 的数据核算；GPU 路径生成 adapter 和留出集评估结果 |

A2 第 6.2 节需要在 JupyterLab 打开的新 Terminal 中按 Notebook 的命令启动 8000 端口服务；等日志显示服务就绪，再回到 Notebook 运行连接检查。B2 复用该服务。完成 B2 后，如果显存不足，可以在终端确认服务对应的进程并停止**自己启动的服务**，再运行 B3/B4；不要结束其他人的进程。B3 会临时使用 8001 端口并在验证后关闭自己启动的服务。

B3/B4 还需要 `models/Qwen3-1.7B`。如果 A2 关闭了 FP8 对照、尚未下载该模型，可在已激活课程环境且设置过变量的终端运行：

```bash
python -c 'from modelscope import snapshot_download; import os; snapshot_download("Qwen/Qwen3-1.7B", local_dir=os.path.join(os.environ["COURSE_MODELS_DIR"], "Qwen3-1.7B"))'
```

B4 的原始教学合成数据内嵌在 Notebook 中，首次运行时写入 B4 产物目录；已有输入文件不会被覆盖。模型输出有随机性，也可能出错；请对照原始回答，不要把示例分数当作临床结论。

## 产物在哪里

以下为按上面的变量设置运行时的位置，均相对仓库根目录；Notebook 运行输出显示在 Jupyter 中，手动保存后写入 Notebook 文件。

| 位置 | 内容 |
| --- | --- |
| `models/` | 下载的 Qwen 和 embedding 模型 |
| `logs/vllm-service.log` | 按 A2 终端命令启动的服务日志 |
| `A2_vLLM部署与量化/logs/` | A2 离线推理日志；若设置 `COURSE_LOG_DIR`，则以该目录为准 |
| `runs/b3/` | B3 训练与合并日志、`adapter/` 和 `merged/` |
| `runs/b4/` | B4 生成的数据、训练日志、`adapter/` 和 `eval_results.json` |

模型、环境、缓存和运行产物不提交到本仓库。

## 常见问题

| 现象 | 先检查什么 |
| --- | --- |
| `ModuleNotFoundError` 或找不到 `llamafactory-cli` | Notebook 是否选对内核；对应环境是否安装完成；用 `sys.executable` 检查内核，而不是只看终端 PATH |
| 内核列表没有课程或训练内核 | 安装命令是否成功；启动 JupyterLab 的进程是否继承了项目的 `JUPYTER_DATA_DIR`；检查后重启服务 |
| 模型下载失败或找不到权重 | 网络能否访问 ModelScope；模型路径和配额是否正确；先完成下载，再重跑相应单元 |
| vLLM 报 socket 路径过长 | 从仓库根目录重新执行上面的短临时路径设置，并从该终端重启 JupyterLab 或 vLLM |
| A2/B2 连接失败 | 确认 A2 服务已启动、8000 端口和模型 ID 正确；查看 `logs/vllm-service.log`。B2 使用 `COURSE_REQUIRE_SERVICE=1` 可让连接失败显式报错 |
| 训练或服务显存不足 | 用 `nvidia-smi` 查看 GPU 及占用，确认其他任务结束；先完成 B2，再停止自己启动的 A2 服务后运行微调 |
| 下载或安装报磁盘不足 | 检查平台个人配额及缓存，不要只看 `df -h`；确认哪些文件属于本次任务后再清理 |
| 合并模型无法被 vLLM 加载或依赖冲突 | 核对两套环境和 README 的固定版本；分别运行 `python -m pip check`，在所选环境中排查，不要随意升级其中一端 |

## 交给 Agent 执行

执行细节见 [AGENTS.md](AGENTS.md)。可以把下面的提示词复制给能访问目标机器的 Agent，并补充你的运行环境及限制。SSH 密码、API 密钥等凭据请通过你使用的工具的安全方式提供，不要写进公开仓库。

```text
请在我指定的机器上，使用独立的新目录克隆并运行：
https://github.com/sjlmg/medical-ai-course-notebooks

先阅读 README.md 和 AGENTS.md，检查 GPU、驱动、磁盘配额、网络和端口；
按说明分别建立课程和训练环境，不要修改已有项目或其他进程。
按 A1 → A2 → B2 → B3 → B4 验证，记录安装、模型下载、每本 Notebook
的通过、失败或跳过情况，保留日志，并说明 GPU 训练和服务调用是否真实完成。
如果资源不足或某一步失败，给出具体原因和已完成的部分，不要把跳过报告为通过。
我的机器环境和限制：<在此填写>
```

更详细的执行约束见 [AGENTS.md](AGENTS.md)。

## 实测记录

2026 年 12 月 1 日，在新建 OpenBayes Linux 容器（Python 3.12.13、RTX 4090 24 GB）中，从 GitHub 克隆并安装环境后，A1、A2、B2、B3、B4 均完成 GPU 路径测试，包括 A2 的 BF16/FP8 对照、B2 的端到端生成、B3 的训练及合并模型 API、B4 的训练及留出集评估。另用空虚拟环境验证了上文固定版本的安装和 `pip check`。本次测试中 B2 的 Hit@1 为 5/6、Hit@3 为 6/6；这些结果仅对应当时的版本、模型、数据和设备，不保证其他环境完全一致。

## 来源与许可

本仓库自有内容按根目录的 MIT License 许可。B3 教学流程参考 [LLaMA-Factory 官方 Colab](https://colab.research.google.com/drive/1d5KQtbemerlSDSxZIfAaWXhKr30QypiK)，已为本课程改写；该 Colab 本身的许可未能独立确认。[LLaMA-Factory 项目](https://github.com/hiyouga/LlamaFactory)采用 Apache-2.0 许可，其代码、模型权重及其他第三方依赖分别遵循各自许可。
