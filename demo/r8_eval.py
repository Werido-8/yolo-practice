"""Evaluate frozen R8 and the historical checkpoints on the same real drawings."""

import argparse
import csv
from pathlib import Path

import torch

from . import eval_rounds as scoring
from .dataset import sha256
from .r8_data import ROOT, boxes_of, load_registry, merged_drawings, training_regions
from .r8_training import FREEZE_NOTE, verified_path
from .r7_training import MODEL_NAMES
from .source_exclusions import SourceExclusions
from .webui_review import read_json, write_json


def reference_sets(dataset, manifest):
    exclusions = SourceExclusions()
    if sha256(ROOT / "registry.json") != manifest["registry_sha256"]:
        raise ValueError("The source registry differs from the registry used to rebuild R8")
    old = {d["drawing_id"]: d for d in load_registry(active_answers=False)["drawings"]
           if d["role"] == "evaluation"}
    selection = {d["drawing_id"]: d for d in merged_drawings(promote_selection=True) if d["role"] == "selection"}
    sets = {"内部测试 v2": [], "内部测试 v1": [], "选权集": []}
    for d in manifest["drawings"]:
        if d["role"] not in {"selection", "evaluation"}:
            continue
        image = verified_path(dataset, d, "image", exclusions)
        labels = verified_path(dataset, d, "labels", exclusions)
        boxes = boxes_of(labels, d["width"], d["height"])
        ready = {**d, "image": str(image), "boxes": boxes}
        if d["role"] == "selection":
            if "selection_ignored" in d:
                ready["ignored"] = d["selection_ignored"]
            elif d.get("ignored"):
                original = selection[d["drawing_id"]]
                if original["image_sha256"] != d["source_image_sha256"]:
                    raise ValueError(f"Selection source changed: {d['drawing_id']}")
                kept, ignored, _ = training_regions(original)
                if sorted(kept) != sorted(map(tuple, boxes)):
                    raise ValueError(f"Selection labels changed: {d['drawing_id']}")
                ready["ignored"] = ignored
            sets["选权集"].append(ready)
            continue
        before = old[d["drawing_id"]]
        if before["image_sha256"] != d["image_sha256"]:
            raise ValueError(f"The v1 and v2 image hashes differ: {d['drawing_id']}")
        sets["内部测试 v2"].append(ready)
        sets["内部测试 v1"].append({**ready, "boxes": before["boxes"], "ignored": before.get("ignored")})
    if [len(group) for group in sets.values()] != [9, 9, 9]:
        raise ValueError("Expected nine real drawings in each evaluation group")
    if sets["内部测试 v1"] == sets["内部测试 v2"] or not any(
            d.get("answer_version") == "v2" for d in sets["内部测试 v2"]):
        raise ValueError("No corrected internal reference")
    return sets


def markdown(result):
    def fmt(value):
        return "—" if value is None else f"{value:.3f}"

    lines = [
        "# R6、R7、R8 真实图复评",
        "",
        "统一采用 896 px 滑窗、640 px 模型输入、置信度下限 0.25。"
        "工作点和混淆矩阵使用 IoU ≥ 0.50 的一对一匹配。"
        "AP 按置信度排序，在 IoU 0.50 和 0.50–0.95（步长 0.05）计算，使用同一个 0.25 置信度下限。",
        "",
        "总体 P、R 为微平均。mAP 为有参考框类别的宏平均。共有类 mAP 使用三模型均输出的类别。"
        "只计各页标注范围内的类别。选权图的无法确认区沿用遮挡，落入忽略区的预测不计分。"
        "矩阵行是真值、列是预测，表中省略零单元格。",
        "",
        "内部测试是前轮已看过的 9 张真实开发留出图。v1、v2 使用相同图像。"
        "本轮只评真实图，选权集单独列出。opus_approved 的标注未经电气专业人员确认。",
    ]
    for split, group in result["splits"].items():
        lines += ["", f"## {split}", "", f"参考指纹 `{group['reference_sha256']}`", "",
                  "| 模型 | P | R | F1 | mAP50 | mAP50–95 | 共有类 mAP50 | 共有类 mAP50–95 | TP | FP | FN |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for model, report in group["models"].items():
            total = report["groups"]["all"]["total"]
            full, common = report["map_all_classes"], report["map_common_classes"]
            fields = [total["precision"], total["recall"], total["f1"], full["map50"], full["map50_95"],
                      common["map50"], common["map50_95"]]
            lines.append(f"| {model} | {' | '.join(map(fmt, fields))} | {total['tp']} | "
                         f"{total['fp']} | {total['fn']} |")
        for model, report in group["models"].items():
            all_pages = report["groups"]["all"]
            lines += ["", f"### {model} 逐类指标", "",
                      "| 类别 | 参考 | P | R | AP50 | AP50–95 | TP | FP | FN |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for name in MODEL_NAMES:
                row = all_pages["classes"].get(name, {})
                scores = " | ".join(fmt(row.get(k)) for k in ("precision", "recall", "ap50", "ap50_95"))
                lines.append(f"| {name} | {row.get('reference', 0)} | {scores} | {row.get('tp', 0)} | "
                             f"{row.get('fp', 0)} | {row.get('fn', 0)} |")
            lines += ["", f"### {model} 混淆矩阵", "", "| 真值 | 预测 | 数量 |", "|---|---|---:|"]
            names = result["confusion_matrix_labels"]
            for i, matrix_row in enumerate(all_pages["confusion_matrix"]):
                lines += [f"| {names[i]} | {names[j]} | {count} |" for j, count in enumerate(matrix_row) if count]
    lines += ["", "## 默认模型建议", ""]
    v2 = result["splits"]["内部测试 v2"]["models"]
    before, after = (v2[model]["groups"]["all"]["classes"] for model in ("R6", "R8"))
    for name in MODEL_NAMES:
        a, b = before.get(name, {}).get("tp", 0), after.get(name, {}).get("tp", 0)
        fp_a, fp_b = before.get(name, {}).get("fp", 0), after.get(name, {}).get("fp", 0)
        if a != b or fp_a != fp_b:
            lines.append(f"- {name} 的正确数 {a} → {b}，误检 {fp_a} → {fp_b}。")
    decision = result["replacement"]
    lines += ["", "建议替换 R6。" if decision["replace_default"] else "建议保留 R6。"]
    lines += [f"- {reason}。" for reason in decision["reasons"]]
    return "\n".join(lines) + "\n"


def finish_reports(run, phase, record, result):
    with (run / "fit/results.csv").open(encoding="utf-8", newline="") as stream:
        epochs = list(csv.DictReader(stream))
    best = next(row for row in epochs if int(row["epoch"]) == record["selected_epoch"])
    train_note = phase / "train.md"
    text = train_note.read_text(encoding="utf-8").split("\n## 实际训练\n", 1)[0].rstrip()
    text += (
        f"\n\n## 实际训练\n\n"
        f"实际运行 {len(epochs)} 轮，用时 {record['elapsed_seconds'] / 60:.1f} 分钟。"
        f"选中第 {record['selected_epoch']} 轮，选权图块 mAP50 为 {float(best['metrics/mAP50(B)']):.4f}，"
        f"mAP50–95 为 {record['selection_fitness']:.4f}。"
        "逐轮统计见 `fit/results.csv`，原始日志见 [train.log](train.log)。"
        + ("续训日志见 [train-resume.log](train-resume.log)。" if record.get("resume") else "")
        + "\n"
    )
    train_note.write_text(text, encoding="utf-8")
    v2 = result["splits"]["内部测试 v2"]
    lines = [
        "# R8 实验训练汇总", "",
        "重建了真实图数据集，含 137 张训练图、9 张选权图和 9 张内部测试图。"
        "选权集包含 7 个电动机框与 5 个电压互感器框。opus_approved 的标注未经电气专业人员确认。",
        "",
        f"使用 R7 初始化，第 {record['selected_epoch']} 轮在选权图块的 mAP50–95 为 "
        f"{record['selection_fitness']:.4f}，权重 SHA-256 为 `{record['best_sha256']}`。", "",
        "## 内部测试 v2", "",
        "| 模型 | P | R | F1 | 共有类别 mAP50 | 共有类别 mAP50–95 | 误检 | 漏检 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, report in v2["models"].items():
        total, ap = report["groups"]["all"]["total"], report["map_common_classes"]
        lines.append(f"| {model} | {total['precision']:.3f} | {total['recall']:.3f} | {total['f1']:.3f} | "
                     f"{ap['map50']:.3f} | {ap['map50_95']:.3f} | {total['fp']} | {total['fn']} |")
    decision = result["replacement"]
    lines += ["", "建议替换默认 R6。" if decision["replace_default"] else "建议保留默认 R6。"]
    lines += [f"- {reason}。" for reason in decision["reasons"]]
    lines += ["", "逐类变化、混淆矩阵、内部测试 v1 和选权集对比见 [eval.md](eval.md)。"
              "数据审计见 [dataset.md](dataset.md)，冻结与超参见 [train.md](train.md)。", ""]
    tests = (phase / "tests.log").read_text(encoding="utf-8", errors="replace")
    test_summary = next((line for line in tests.splitlines() if line.startswith("Ran ")), "")
    if test_summary:
        lines.append(f"全量测试结果为 `{test_summary}`，日志状态为 "
                     f"`{'OK' if 'OK' in tests.splitlines() else 'FAILED'}`。 [tests.log](tests.log)")
    plant_audit = phase / "plant-audit.md"
    if plant_audit.is_file():
        lines += ["", plant_audit.read_text(encoding="utf-8").rstrip()]
    (phase / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(run, phase):
    record = read_json(run / "provenance.json")
    dataset = Path(record["dataset"])
    exclusions = SourceExclusions()
    manifest_file = dataset / "manifest.json"
    if (record.get("status") != "frozen" or record["best_sha256"] not in FREEZE_NOTE.read_text(encoding="utf-8")
            or record["best_sha256"] not in (phase / "train.md").read_text(encoding="utf-8")
            or sha256(run / "fit/weights/best.pt") != record["best_sha256"]
            or exclusions.excludes(dataset) or sha256(manifest_file) != record["dataset_manifest_sha256"]):
        raise ValueError("The checkpoint, dataset and both freeze notes must agree before evaluation")
    analysis = phase / "runtime-analysis.md"
    if analysis.is_file():
        train_note = phase / "train.md"
        note = train_note.read_text(encoding="utf-8")
        if "## R7 与 R8 运行时间对照" not in note:
            train_note.write_text(note.rstrip() + "\n\n" + analysis.read_text(encoding="utf-8"), encoding="utf-8")
    plant_audit = phase / "plant-audit.md"
    if plant_audit.is_file():
        phase_report = phase / "report.md"
        note = phase_report.read_text(encoding="utf-8")
        if "## 厂内图封存登记" not in note:
            phase_report.write_text(note.rstrip() + "\n\n" + plant_audit.read_text(encoding="utf-8"), encoding="utf-8")
    torch.set_num_threads(8)
    manifest = read_json(manifest_file)
    names = manifest["class_names"]
    profiles = {"R6": scoring.PROFILES["r6"], "R7": scoring.PROFILES["r7"], "R8": run / "device_profile.json"}
    splits = {}
    for split, drawings in reference_sets(dataset, manifest).items():
        models = {}
        for model, profile in profiles.items():
            print(f"{split} {model}", flush=True)
            models[model] = scoring.evaluate(profile, drawings, names, ap_confidence=scoring.CONFIDENCE)
        common = [n for n in MODEL_NAMES if all(n in r["classes_in_model"] for r in models.values())]
        for report in models.values():
            group = report["groups"]["all"]
            report.update(map_all_classes=scoring.mean_ap(group, MODEL_NAMES),
                          map_common_classes=scoring.mean_ap(group, common))
        splits[split] = {"models": models, "drawings": [d["drawing_id"] for d in drawings], "common_classes": common,
                         "reference_sha256": scoring.reference_digest(drawings)}
    v2 = splits["内部测试 v2"]
    result = {"domain": "real", "confidence": scoring.CONFIDENCE, "iou": scoring.MATCH_IOU,
              "tile_size": scoring.TILE_SIZE, "dataset_manifest_sha256": record["dataset_manifest_sha256"],
              "confusion_matrix_labels": [*names, "background"], "splits": splits,
              "replacement": scoring.replacement(v2["models"]["R6"], v2["models"]["R8"], v2["common_classes"])}
    write_json(phase / "eval.json", result)
    (phase / "eval.md").write_text(markdown(result), encoding="utf-8")
    finish_reports(run, phase, record, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--phase", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.run, args.phase)
