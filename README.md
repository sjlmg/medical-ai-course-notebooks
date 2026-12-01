# 医学 AI 课程实践 Notebook

本仓库包含五个练习，适合在个人电脑、实验室服务器或云主机上学习大模型的基本使用、部署、RAG 和微调。仓库不包含讲义和 PPT；B1 暂无 Notebook。

| 单元 | 内容 |
| --- | --- |
| A1 | 模型选型、环境检查与基础推理 |
| A2 | vLLM 部署、API 调用与量化对照 |
| B2 | RAG 文本切块、向量检索与生成 |
| B3 | 使用 LLaMA-Factory 进行 LoRA 微调 |
| B4 | 教学数据构建、微调与评估 |

示例均为教学合成内容，不作为临床依据，请勿输入真实患者信息。

## 运行条件

- **Linux x86_64 + NVIDIA GPU**：可运行完整课程，包括 vLLM 服务和微调。Windows 用户可以在支持 NVIDIA GPU 的 WSL2 Linux 环境中使用这套流程。
- **macOS 或 Windows 本机**：可运行 A1 的 CPU 推理、B2 的检索和 B4 的数据构建。A2 的 vLLM 部署及 B3/B4 的 GPU 微调使用 Linux + NVIDIA GPU 环境。
- 首次运行需要 Git、Python、网络以及模型和依赖所需的磁盘空间；云主机还需留意个人配额和计费。建议使用 Python 3.12。

## 安装

在终端执行，首次克隆后进入项目目录：

```bash
git clone https://github.com/sjlmg/medical-ai-course-notebooks.git
cd medical-ai-course-notebooks
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name medical-course --display-name 'Python (Medical AI Course)'
```

Windows PowerShell 中创建和激活环境使用下面两行，其余步骤相同：

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

`requirements.txt` 会按操作系统安装对应依赖：Linux x86_64 环境包含 vLLM 和 LLaMA-Factory，其余系统安装基础推理和检索依赖。GPU 运行还需安装与硬件兼容的 NVIDIA 驱动；遇到安装问题可参考 [vLLM 安装文档](https://docs.vllm.ai/en/v0.21.0/getting_started/installation/gpu/)和 [PyTorch 安装文档](https://pytorch.org/get-started/locally/)。

## 启动与使用

Linux、macOS 或 WSL2 中，从项目根目录设置运行路径并启动 JupyterLab：

```bash
export COURSE_ROOT="$PWD"
export COURSE_MODELS_DIR="$COURSE_ROOT/models"
export COURSE_RUNS_DIR="$COURSE_ROOT/runs"
export B4_OUT_DIR="$COURSE_ROOT/runs/b4"
mkdir -p "$COURSE_MODELS_DIR" "$COURSE_RUNS_DIR"
export TMPDIR="$(mktemp -d /tmp/medical-ai-XXXXXX)"
jupyter lab --no-browser
```

Windows PowerShell 用户在项目根目录使用：

```powershell
$env:COURSE_ROOT = (Get-Location).Path
$env:COURSE_MODELS_DIR = Join-Path $env:COURSE_ROOT 'models'
$env:COURSE_RUNS_DIR = Join-Path $env:COURSE_ROOT 'runs'
$env:B4_OUT_DIR = Join-Path $env:COURSE_RUNS_DIR 'b4'
jupyter lab --no-browser
```

在本机浏览器打开终端显示的 JupyterLab 链接。远程服务器或云主机可使用平台提供的访问方式，或通过 SSH 端口转发访问。若以 root 运行 JupyterLab，在启动命令后加 `--allow-root`。

在 JupyterLab 打开对应目录的 `notebook.ipynb`，选择 **Python (Medical AI Course)** 内核，按 **A1 → A2 → B2 → B3 → B4** 的顺序运行。部分 Notebook 中提及的 OpenBayes 课程或训练内核名称是早期环境的名称，此处统一选择本项目内核即可。

- **A1**：下载 Qwen3-0.6B，运行基础推理。
- **A2**：按 Notebook 第 6.2 节在终端启动 vLLM 服务，再运行 API 调用；BF16/FP8 量化对照可按设备能力选择。只运行基础流程时，可在启动 JupyterLab 前设置 `COURSE_RUN_FP8=0`。
- **B2**：运行检索，并复用 A2 的服务完成 RAG 生成。
- **B3**：运行 LoRA 训练、前后对比、合并和部署验证，需要 Qwen3-1.7B 权重。若 A2 没有下载该模型，可在已激活虚拟环境并设置运行路径的终端执行：
  ```bash
  python -c "from modelscope import snapshot_download; import os; snapshot_download('Qwen/Qwen3-1.7B', local_dir=os.path.join(os.environ['COURSE_MODELS_DIR'], 'Qwen3-1.7B'))"
  ```

- **B4**：构建合成数据、训练并评估；教学数据已经内嵌在 Notebook 中。

完成 B2 后，可在开始微调前停止自己启动的 A2 服务以释放显存。模型下载在 `models/`，训练及评估产物在 `runs/`。

## 给 Agent 的提示词

将下面的内容连同机器环境和使用限制发给 Agent，具体执行约束见 [AGENTS.md](AGENTS.md)：

```text
请克隆 https://github.com/sjlmg/medical-ai-course-notebooks，阅读 README.md 和 AGENTS.md。
在独立目录创建虚拟环境，用 requirements.txt 安装依赖，并按 A1 → A2 → B2 → B3 → B4 运行。
先检查机器的系统、GPU、磁盘、网络和端口，不要修改已有项目或其他进程。
记录每个 Notebook 的执行结果、日志位置，以及实际完成和跳过的步骤。
我的机器环境和限制：<在此填写>
```

## 来源与许可

本仓库自有内容采用 MIT License。B3 教学流程参考 [LLaMA-Factory 官方 Colab](https://colab.research.google.com/drive/1d5KQtbemerlSDSxZIfAaWXhKr30QypiK)，已为本课程改写；[LLaMA-Factory 项目](https://github.com/hiyouga/LlamaFactory)采用 Apache-2.0 许可。模型权重和其他第三方依赖遵循各自许可。
