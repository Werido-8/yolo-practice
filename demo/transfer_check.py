"""Check that a copied working directory is complete before training. Reads bytes only; never decodes drawings."""

import json
from pathlib import Path

import torch

from .dataset import rows, sha256
from .infer import read_device_profile

DATASET = Path("data/datasets/r8_real_20261224")
REGISTRY = Path("data/original_labels/r8/registry.json")
PLANT = Path("data/original_labels/plant_actual_01/v1/FROZEN.json")
REVIEW = Path("data/review_archive")


def missing_files():
    for version in ("r6", "r7"):
        profile = Path(f"runs/core_classes_{version}/device_profile.json")
        try:
            read_device_profile(profile)
        except (OSError, ValueError) as error:
            yield f"{version.upper()} 权重：{error}"
    try:
        manifest = json.loads((DATASET / "manifest.json").read_text(encoding="utf-8"))
        if sha256(REGISTRY) != manifest["registry_sha256"]:
            yield f"来源登记与数据集不一致：{REGISTRY}"
    except OSError as error:
        yield f"R8 数据集：{error}"
    else:
        for item in [*manifest["drawings"], *manifest["training_tiles"]]:
            for kind in ("image", "labels"):
                path = DATASET / item[kind]
                if not path.is_file() or sha256(path) != item[f"{kind}_sha256"]:
                    yield f"缺失或已改变：{path}"
    if not Path("data/original_labels/restricted_names.txt").is_file():
        yield "缺少封存名称表：data/original_labels/restricted_names.txt"
    if not REVIEW.is_dir():
        yield f"缺少复核归档：{REVIEW}"
    try:
        pages = json.loads(PLANT.read_text(encoding="utf-8"))["pages"]
        for key, page in pages.items():
            if not Path(page["image"]).is_file():
                yield f"缺少厂内测试页图像：{key}"
    except OSError as error:
        yield f"厂内测试答案：{error}"
    try:
        for row in rows():
            if row["source"] and not Path(row["source"]).is_file():
                yield f"缺少登记图纸：{row['drawing_id']}"
    except OSError as error:
        yield f"图纸登记：{error}"


def main():
    gpu = torch.cuda.is_available()
    print(f"PyTorch {torch.__version__}，显卡：{torch.cuda.get_device_name(0) if gpu else '不可用'}")
    if gpu:
        print(f"显卡计算测试：{(torch.ones(64, 64, device='cuda') @ torch.ones(64, 64, device='cuda')).sum().item():.0f}（应为 262144）")
    problems = list(missing_files())
    print("\n".join(problems) if problems else "文件齐全，指纹一致。")
    raise SystemExit(bool(problems) or not gpu)


if __name__ == "__main__":
    main()
