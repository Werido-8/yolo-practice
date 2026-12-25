# 交接：在新电脑（RTX 5060 Ti 16GB）继续训练 R8

更新于 2026-12-26。

## 当前结论

- 默认模型是 **R6**，**R7** 是可切换的实验版。两者都不需要重新训练。
- **R8 需要重新训练**，与换电脑无关。上一次训练在第 9 轮续训时损坏，有效训练只有 8 轮，已作废。
- 重新训练从 R7 权重出发，数据已经准备好，不需要重新标注。
- R8 尚无真实图成绩，目前不能说它比 R6 或 R7 好。

## 目标

识别静态电气一次接线图中的设备、线路和候选拓扑，供人工核对。当前阶段的目标是训练出正式 R8，用真实图与 R6、R7 比较。只有真实图表现提高，并经用户同意，才替换默认的 R6。

## 进度

| 阶段 | 状态 |
|---|---|
| R6、R7 训练与冻结 | 完成 |
| 标注复核、旧标注修正、公开图纸补充 | 完成（AI 标注、AI 审核，未经电气专业人员确认） |
| R8 数据集 | 完成：训练 137 张（415 个图块），选权 9 张，评测 9 张 |
| R8 首次 CPU 训练 | 作废，见 `training/15-r8-cpu-attempt.md` |
| **R8 正式训练** | **待做，从这里继续** |
| 9 张真实图上比较 R6、R7、R8 | 待做，命令已备好 |
| 厂内图一次性测试 | 待做，答案已冻结，评分入口尚未编写 |
| 是否替换默认模型 | 待用户决定 |

R6、R7 在 9 张真实评测图上的成绩（置信度 0.25，IoU 0.5）：

| 答案版本 | R6 F1 | R7 F1 |
|---|---:|---:|
| 旧答案 v1 | 0.5211 | 0.5344 |
| 修正后 v2 | 0.5277 | 0.5357 |

这 9 张图在前几轮已看过结果，属于开发留出图，不是盲测。

## 搬迁步骤

项目路径请保持为 `D:\Work\Projects\Demo\YOLO`，部分登记记录使用了绝对路径。新电脑没有 D 盘时，先用 `subst D: C:\某个目录` 映射一个。`subst` 重启后失效，需要重新执行。

1. 安装 Git、[uv](https://docs.astral.sh/uv/) 和最新的 NVIDIA 驱动。
2. 克隆代码：

   ```powershell
   git clone https://github.com/Werido-8/yolo-practice.git D:\Work\Projects\Demo\YOLO
   ```

3. 把旧电脑生成的 `yolo-transfer.zip` 解压到 `D:\Work`，允许合并文件夹。包内有标注、数据集、权重、训练记录和复核记录。
4. 把旧电脑的整个 `D:\Work\Projects\Demo\YOLO\DOCS` 复制到新电脑相同位置。
5. 安装环境。RTX 50 系列需要 CUDA 12.8 或更高版本的 PyTorch：

   ```powershell
   Set-Location D:\Work\Projects\Demo\YOLO
   uv venv --python 3.12.13 .venv
   uv pip install --python .venv/Scripts/python.exe --index https://download.pytorch.org/whl/cu128 torch==2.9.1+cu128 torchvision==0.24.1+cu128
   uv pip install --python .venv/Scripts/python.exe -r requirements.txt
   $env:PYTHONIOENCODING = 'utf-8'
   ```

6. 检查显卡、文件和测试。三项都通过后再训练：

   ```powershell
   .venv/Scripts/python.exe -m demo.transfer_check
   .venv/Scripts/python.exe -m unittest discover -s tests
   ```

压缩包和 `DOCS` 含厂内图纸及有版权的资料。请用移动硬盘或局域网传输，不要上传到 GitHub 或公开网盘。

## 训练 R8

```powershell
New-Item -ItemType Directory -Force runs/r8_gpu_notes | Out-Null
cmd /c ".venv\Scripts\python.exe -m unittest discover -s tests > runs\r8_gpu_notes\tests.log 2>&1"
.venv/Scripts/python.exe -u -m demo.r8_training --dataset data/datasets/r8_real_20261224 --run runs/core_classes_r8_gpu --phase runs/r8_gpu_notes
```

- 检测到显卡时自动使用，也可以用 `--device 0` 指定。
- 参数在 `demo/r8_training_config.json`：24 轮，早停耐心 8，批大小 8，输入 640，AdamW，学习率 0.001。第一次训练保持这些参数，便于与既定方案对应。
- 已关闭混合精度。检查点保留全精度优化器状态，避免上次的续训损坏。
- 中断后在同一命令末尾加 `--resume`。续训第一轮若分类损失突然增大，停止并从 R7 重新训练，换一个新的 `--run` 目录。
- 旧 CPU 训练第 8 轮的选权 mAP50–95 为 0.356，当时仍在上升。它只用于判断训练是否正常，不是真实图成绩。
- 训练完成会生成 `training/15-r8-freeze.md`，权重从此冻结。该文件存在时程序会拒绝再次训练。

## 比较与测试

1. 比较 R6、R7、R8：

   ```powershell
   .venv/Scripts/python.exe -u -m demo.r8_eval --run runs/core_classes_r8_gpu --phase runs/r8_gpu_notes
   ```

   报告在 `runs/r8_gpu_notes/eval.md`，包含总体和逐类的 P、R、mAP、误检、漏检及混淆矩阵。推理固定使用 CPU，以便与历史成绩一致。

2. 厂内图测试的页码划分、答案位置和规则见随包的 `data/review_archive/HANDOFF_PRIVATE.md`。评分入口需要新写，可复用 `demo/eval_rounds.py`。先在非厂内图上验证代码，再对厂内图只运行一次。

3. 汇报结果和建议，由用户决定是否替换 R6。

## 必须遵守

- 同一来源、同一文件或同一张图，不能同时出现在训练、选权和测试中。
- 封存图纸不得打开、渲染或识别。仿真测试集不得用于训练。
- 测试答案冻结后不改。发现错误时另建新版本，两版成绩都列出。
- AI 审核不能记为人工审核通过。报告须写明答案由 AI 标注。
- 无法判断的设备标为忽略区域，不猜类别。
- 真实图和仿真图的成绩分开报告，不编造或外推精度。
- 保留所有历史权重、配置、清单和报告。
- 图纸、权重、厂内结果、坐标和封存信息不得推送。仓库是公开的。
- 厂内图纸不得发给未获用户授权的外部模型服务。

标注口径见 `training/14-r8-governance.md`、`data/symbol_catalog.csv` 和随包的内部说明。

## R8 之后

R9 可加入厂内训练页。训练样本中电抗器（42 个框）和电动机（59 个框）偏少；选权集中电压互感器（5 个框）和电动机（7 个框）偏少，相关类别的结论不稳定。

给新电脑代理的提示词见 [PROMPT.md](PROMPT.md)。
