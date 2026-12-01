# 医学 AI 课程实践 Notebook

五个循序渐进的动手练习：模型与环境（A1）、vLLM 部署与量化（A2）、RAG（B2）、LoRA 微调（B3）、合成数据构建与评估（B4）。本仓库不含讲义和 PPT；B1 暂无 Notebook。所有医学示例均为教学合成内容，不作为临床依据，不要输入真实患者信息。

| 单元 | 内容 | 基本条件 |
| --- | --- | --- |
| A1 | 模型下载、Transformers 推理、CPU/GPU 对比 | CPU 可运行但较慢；GPU 推荐 |
| A2 | vLLM 离线推理、API 和 FP8 对照 | Linux、兼容 CUDA 的 NVIDIA GPU；FP8 需要硬件支持 |
| B2 | 切块、向量检索和 RAG | 检索侧可用 CPU；生成侧需要 A2 的服务 |
| B3 | Qwen3-1.7B LoRA 训练、合并与部署 | NVIDIA GPU、训练环境与 vLLM 服务环境 |
| B4 | 数据清洗、拆分、训练和评估 | 数据部分可用 CPU；训练及模型比较需要 GPU |

## 获取与准备

```bash
git clone https://github.com/sjlmg/medical-ai-course-notebooks.git
cd medical-ai-course-notebooks
export COURSE_ROOT="$PWD"
export COURSE_MODELS_DIR="$COURSE_ROOT/models"
export COURSE_RUNS_DIR="$COURSE_ROOT/runs"
export LLAMAFACTORY_DIR="$COURSE_ROOT/LLaMA-Factory"
export B4_OUT_DIR="$COURSE_ROOT/runs/b4"
# 把内核注册和常用缓存也限制在项目目录内。
export JUPYTER_DATA_DIR="$COURSE_ROOT/.jupyter"
export XDG_CACHE_HOME="$COURSE_ROOT/.cache"
export HF_HOME="$COURSE_ROOT/.cache/huggingface"
export MODELSCOPE_CACHE="$COURSE_ROOT/.cache/modelscope"
export PIP_CACHE_DIR="$COURSE_ROOT/.cache/pip"
mkdir -p "$COURSE_MODELS_DIR" "$COURSE_RUNS_DIR" "$JUPYTER_DATA_DIR" "$XDG_CACHE_HOME" "$COURSE_ROOT/.tmp"
# vLLM 的 Unix socket 路径有长度限制；短链接指向项目内的临时目录。
export COURSE_TMP_LINK="$(mktemp -d /tmp/medical-ai-XXXXXX)"
ln -s "$COURSE_ROOT/.tmp" "$COURSE_TMP_LINK/work"
export TMPDIR="$COURSE_TMP_LINK/work"
```

每次打开新终端需要重新设置以上变量；从该终端启动 Jupyter 才能传给内核。短链接只用来缩短临时路径；结束所有相关进程后可删除该链接目录（`rm -rf "$COURSE_TMP_LINK"`），不要删除 `.tmp` 中仍在使用的文件。模型、两套环境和安装缓存可能占用几十 GB，并产生云 GPU 费用；预留空间并确认平台计费和个人存储配额。`df -h` 显示的是文件系统容量，不能代替平台配额查询。首次下载需要访问 ModelScope。B4 的原始教学合成数据内嵌在 Notebook 中，首次运行时写入 B4 产物目录，不覆盖已有输入。

### 环境安装

建议使用 Linux NVIDIA GPU 环境；不同 GPU、驱动、CUDA 和 Python 版本对 PyTorch/vLLM 兼容性有要求。以下配置已在 OpenBayes 新容器、RTX 4090 24 GB、Python 3.12.13 上验证五本 Notebook。测试使用 vLLM 0.21.0、LLaMA-Factory v0.9.5，课程端与训练端均固定 Transformers 4.57.6；课程端 PyTorch 2.11.0+cu130，训练端 PyTorch 2.15.0+cu132。不同镜像仍需按 GPU 与驱动匹配 PyTorch；安装在独立环境，不覆盖平台自带环境。

```bash
# 在仓库目录中；先按 PyTorch 官方说明安装适配 GPU/驱动的 torch。
python3 -m venv .venv-course
. .venv-course/bin/activate
python -m pip install --upgrade pip
python -m pip install 'vllm==0.21.0' 'transformers==4.57.6' 'xgrammar==0.2.5.post1' modelscope accelerate sentencepiece sentence-transformers numpy pandas openai requests jupyterlab ipykernel
python -m pip check
python -m ipykernel install --user --name medical-course --display-name 'Python (Medical Course)'
```

训练用单独环境，以免训练依赖和 vLLM 互相覆盖：

```bash
cd "$COURSE_ROOT"
python3 -m venv .venv-training
. .venv-training/bin/activate
python -m pip install --upgrade pip
# 下行是本次 4090 环境验证的版本；其他平台应按 PyTorch 官方说明匹配驱动。
python -m pip install 'torch==2.15.0'
git clone --branch v0.9.5 --depth 1 https://github.com/hiyouga/LLaMA-Factory.git "$LLAMAFACTORY_DIR"
python -m pip install -e "$LLAMAFACTORY_DIR" 'transformers==4.57.6' modelscope openai pyyaml matplotlib jupyterlab ipykernel
python -m pip check
python -m ipykernel install --user --name medical-training --display-name 'Python (Medical Training)'
```

启动 Jupyter：`cd "$COURSE_ROOT" && . .venv-course/bin/activate && jupyter lab`。A1/A2/B2 选择 **Python (Medical Course)**，B3/B4 选择 **Python (Medical Training)**。更换机器后按各 Notebook 的环境检查确认 CUDA、依赖和内核。课程版与训练版仅是名称，实际运行环境由所选内核决定。

## 运行顺序

1. A1 从上到下执行，会下载 Qwen3-0.6B；内存或时间不足时可跳过 CPU 对照。
2. A2 从上到下执行。默认额外下载 Qwen3-1.7B 和 FP8 权重；只跑基本服务可在启动 Jupyter 前设置 `export COURSE_RUN_FP8=0`。依照 A2 第 6.2 节在终端启动 8000 端口服务，再运行连接单元。
3. B2 复用 A2 服务；没有服务时只验证检索。若要确保生成侧未被跳过，启动 Jupyter 前设置 `export COURSE_REQUIRE_SERVICE=1`。
4. B3/B4 需要 `models/Qwen3-1.7B`。若未运行 A2 的 FP8 对照，可在课程环境先下载：

   ```bash
   python -c 'from modelscope import snapshot_download; import os; snapshot_download("Qwen/Qwen3-1.7B", local_dir=os.path.join(os.environ["COURSE_MODELS_DIR"], "Qwen3-1.7B"))'
   ```

   B3 会训练、合并，并用 8001 端口临时验证；它需要能找到课程环境的 vLLM，在启动 Jupyter 前设 `export COURSE_VLLM_BIN="$COURSE_ROOT/.venv-course/bin/vllm"`。B4 再构建数据、训练和评估。GPU 资源紧张时，运行训练前先自行停止 A2 服务；B2 则需在服务停止前完成。重跑 B3 时 `COURSE_RETRAIN=1` 强制重训。

Notebook 运行结果以当前设备为准。无 GPU 或缺服务时部分单元会明确降级或跳过；“运行结束”不等于训练或端到端生成已验证。运行过程中可能产生模型、日志和权重，均不属于仓库文件。故障排查先核对所选内核、依赖、模型目录、GPU 显存、8000/8001 端口与日志。

给自动化 Agent 的具体操作与验收要求见 [AGENTS.md](AGENTS.md)。

## 来源与许可

本仓库自有内容按根目录的 MIT License 许可。B3 教学流程参考 [LLaMA-Factory 官方 Colab](https://colab.research.google.com/drive/1d5KQtbemerlSDSxZIfAaWXhKr30QypiK)，已为本课程改写；该 Colab 本身的许可未能独立确认。[LLaMA-Factory 项目](https://github.com/hiyouga/LlamaFactory)采用 Apache-2.0 许可，其代码、模型权重及其他第三方依赖分别遵循各自许可。
