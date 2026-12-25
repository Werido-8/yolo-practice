# R8 首次 CPU 训练（已作废，仅留档）

> 第 9 轮续训时优化器状态损坏，有效训练只有 8 轮。不得作为正式 R8，也不得用于评测。

使用 R7 best.pt 初始化。完整复用已学习的 14 类分类头，输出顺序与 R7 一致。
左右翻转和上下翻转独立，各 0.5。逆时针四种方向均匀抽样，每种 0.25。缩放系数 0.65–1.35。
训练图块绕开无法确认区和与其相交的标注。选权仅使用正式选权页生成的图块。

输出类：circuit_breaker, disconnector, transformer, generator, earthing_switch, surge_arrester, fuse, current_transformer, load_switch, motor, voltage_transformer, reactor, capacitor, contactor。R8 相对 R7 无新增类。

完整配置与冻结记录（轮次从 1 开始）

```json
{
  "status": "frozen",
  "options": {
    "epochs": 24,
    "patience": 8,
    "imgsz": 640,
    "batch": 8,
    "workers": 0,
    "device": "cpu",
    "seed": 42,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "lrf": 0.1,
    "warmup_epochs": 2.0,
    "translate": 0.04,
    "scale": 0.35,
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.08,
    "fliplr": 0.5,
    "flipud": 0.5,
    "degrees": 0.0,
    "mosaic": 0.0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "copy_paste": 0.0,
    "close_mosaic": 0,
    "cos_lr": true,
    "deterministic": true,
    "plots": false
  },
  "runtime": {
    "python": "3.12.13",
    "torch": "2.9.1+cpu",
    "ultralytics": "8.3.240",
    "opencv": "4.12.0",
    "pymupdf": "1.26.7"
  },
  "dataset": "data/datasets/r8_real_20261224",
  "dataset_manifest_sha256": "7076b8d1ae5379adb680d0068d15ae02fda002351ad09ba250b3ab34f23bfa92",
  "crop_index_sha256": "7f3c26740eaeabed8dbadac56c78900fa84127461691a5207488f52637c9b51a",
  "selection_metric": "Ultralytics selection-crop box mAP50–95 (largest value, last epoch on exact ties)",
  "start_weights": "runs/core_classes_r7/weights/best.pt",
  "start_sha256": "ae7206135baec8c05e1df7777c43a865b5a5ccc840d8ce683b5428bca6e4f50c",
  "resume": {
    "after_completed_epoch": 8,
    "previous_elapsed_seconds": 3292.93,
    "last_sha256": "328463cc981c75ce3e15c5f80fadc520fca9d2069ba86e5f9daf608aa1d76223",
    "method": "Ultralytics native resume"
  },
  "selected_epoch": 8,
  "selection_fitness": 0.35643,
  "best_sha256": "021a9d42bd5edf6462a7ff32587b03bdf6f50828750e3c46760523370a0ee305",
  "elapsed_seconds": 4610
}
```
