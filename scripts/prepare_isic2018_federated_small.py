#!/usr/bin/env python3
"""Build a reproducible 5% synthetic federated ISIC 2018 segmentation split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import shutil
import zipfile
from pathlib import Path

from PIL import Image


CLIENTS = ("site_A", "site_B", "site_C", "site_D")
SEEDS = tuple(range(5))
STRATA = 4
PARTITION_SEED = 20261204
NON_IID_MATRIX = (
    (0.4, 0.3, 0.2, 0.1),
    (0.1, 0.4, 0.3, 0.2),
    (0.2, 0.1, 0.4, 0.3),
    (0.3, 0.2, 0.1, 0.4),
)

ARCHIVES = {
    "train_images": "ISIC2018_Task1-2_Training_Input.zip",
    "train_masks": "ISIC2018_Task1_Training_GroundTruth.zip",
    "validation_images": "ISIC2018_Task1-2_Validation_Input.zip",
    "validation_masks": "ISIC2018_Task1_Validation_GroundTruth.zip",
    "test_images": "ISIC2018_Task1-2_Test_Input.zip",
    "test_masks": "ISIC2018_Task1_Test_GroundTruth.zip",
}


def allocate(total: int, bins: int) -> list[int]:
    return [total // bins + (index < total % bins) for index in range(bins)]


def allocate_weighted(total: int, weights: tuple[float, ...]) -> list[int]:
    raw = [total * value / sum(weights) for value in weights]
    counts = [math.floor(value) for value in raw]
    order = sorted(
        range(len(weights)), key=lambda index: (-(raw[index] - counts[index]), index)
    )
    for index in order[: total - sum(counts)]:
        counts[index] += 1
    return counts


def split_ranked(records: list[dict], bins: int = STRATA) -> list[list[dict]]:
    ranked = sorted(records, key=lambda item: (item["foreground_fraction"], item["id"]))
    sizes = allocate(len(ranked), bins)
    parts = []
    offset = 0
    for size in sizes:
        parts.append(ranked[offset : offset + size])
        offset += size
    return parts


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def zip_members(path: Path, suffix: str) -> dict[str, str]:
    result = {}
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            name = Path(info.filename).name
            if not name.lower().endswith(suffix):
                continue
            stem = Path(name).stem
            if suffix == ".png":
                stem = stem.removesuffix("_segmentation")
            if stem in result:
                raise ValueError(f"duplicate sample id in {path}: {stem}")
            result[stem] = info.filename
    return result


def foreground_fraction(archive: zipfile.ZipFile, member: str) -> float:
    with archive.open(member) as handle:
        image = Image.open(io.BytesIO(handle.read())).convert("L")
        histogram = image.histogram()
        foreground = sum(histogram[1:])
        return foreground / float(image.width * image.height)


def read_split(source: Path, split: str) -> list[dict]:
    images_path = source / ARCHIVES[f"{split}_images"]
    masks_path = source / ARCHIVES[f"{split}_masks"]
    images = zip_members(images_path, ".jpg")
    masks = zip_members(masks_path, ".png")
    if set(images) != set(masks):
        missing_masks = sorted(set(images) - set(masks))
        missing_images = sorted(set(masks) - set(images))
        raise ValueError(
            f"unpaired {split}: missing_masks={missing_masks[:3]} "
            f"missing_images={missing_images[:3]}"
        )
    records = []
    with zipfile.ZipFile(masks_path) as mask_zip:
        for sample_id in sorted(images):
            records.append(
                {
                    "id": sample_id,
                    "image_member": images[sample_id],
                    "mask_member": masks[sample_id],
                    "foreground_fraction": foreground_fraction(
                        mask_zip, masks[sample_id]
                    ),
                }
            )
    return records


def assign_clients(records: list[dict], split_index: int) -> dict[str, list[dict]]:
    assigned = {client: [] for client in CLIENTS}
    for stratum, part in enumerate(split_ranked(records)):
        shuffled = list(part)
        random.Random(PARTITION_SEED + split_index * 10000 + stratum * 1000).shuffle(
            shuffled
        )
        counts = allocate_weighted(len(shuffled), NON_IID_MATRIX[stratum])
        offset = 0
        for client_index, count in enumerate(counts):
            for record in shuffled[offset : offset + count]:
                assigned[CLIENTS[client_index]].append(
                    {**record, "global_stratum": stratum}
                )
            offset += count
    for client in CLIENTS:
        assigned[client].sort(key=lambda item: item["id"])
    return assigned


def select_training(
    candidates: dict[str, list[dict]], seed: int, sample_counts: dict[str, int]
) -> dict[str, list[dict]]:
    selected = {}
    for client_index, client in enumerate(CLIENTS):
        chosen = []
        parts = split_ranked(candidates[client])
        counts = allocate(sample_counts[client], STRATA)
        for stratum, (part, count) in enumerate(zip(parts, counts)):
            rng = random.Random(seed + client_index * 10000 + stratum * 1000)
            sampled = rng.sample(part, count)
            chosen.extend({**record, "local_stratum": stratum} for record in sampled)
        selected[client] = sorted(chosen, key=lambda item: item["id"])
    return selected


def extract_member(archive: zipfile.ZipFile, member: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(member) as source, destination.open("wb") as target:
        shutil.copyfileobj(source, target, length=4 * 1024 * 1024)


def materialize(
    source: Path,
    split: str,
    records_by_client: dict[str, list[dict]],
    output: Path,
) -> list[dict]:
    image_zip_path = source / ARCHIVES[f"{split}_images"]
    mask_zip_path = source / ARCHIVES[f"{split}_masks"]
    rows = []
    with zipfile.ZipFile(image_zip_path) as image_zip, zipfile.ZipFile(
        mask_zip_path
    ) as mask_zip:
        for client in CLIENTS:
            for record in records_by_client[client]:
                image_name = f'{record["id"]}.jpg'
                mask_name = f'{record["id"]}_segmentation.png'
                image_rel = Path(client) / "images" / image_name
                mask_rel = Path(client) / "masks" / mask_name
                extract_member(image_zip, record["image_member"], output / image_rel)
                extract_member(mask_zip, record["mask_member"], output / mask_rel)
                rows.append(
                    {
                        "client": client,
                        "id": record["id"],
                        "image": image_rel.as_posix(),
                        "mask": mask_rel.as_posix(),
                        "foreground_fraction": f'{record["foreground_fraction"]:.12f}',
                        "global_stratum": record["global_stratum"],
                        "local_stratum": record.get("local_stratum", ""),
                    }
                )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def selection_digest(selected: dict[str, list[dict]]) -> str:
    lines = [
        f'{client}/{record["id"]}'
        for client in CLIENTS
        for record in selected[client]
    ]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def distribution(records: dict[str, list[dict]]) -> dict:
    return {
        client: {
            "count": len(records[client]),
            "global_stratum_counts": [
                sum(item["global_stratum"] == stratum for item in records[client])
                for stratum in range(STRATA)
            ],
            "foreground_fraction_mean": sum(
                item["foreground_fraction"] for item in records[client]
            )
            / len(records[client]),
        }
        for client in CLIENTS
    }


def write_readme(output: Path, manifest: dict) -> None:
    counts = manifest["formal_training_counts"]
    text = f"""# ISIC 2018 5% 小样本联邦分割数据集

## 协议身份

- 场景：人工构造的合成非 IID 联邦客户端，不宣称是真实多中心数据。
- 客户端：4 个（site_A 至 site_D）。
- 正式训练比例：5%，共 {sum(counts.values())}/2594 张。
- 每客户端训练数：{counts}。
- 正式种子：0、1、2、3、4。
- 官方测试集：1000 张全部保留，固定客户端归属，所有方法完全相同。
- 官方验证集：100 张保留用于数据审计，不参与配置选择。
- 剩余 95% 官方训练图像：排除，不作为验证集或测试集。

## 客户端构造

按掩膜前景面积对每个官方集合独立排序并分成四个等频层，再使用预注册的
40%/30%/20%/10% 循环分配矩阵构造中等程度非 IID 客户端。客户端候选池、
验证集归属和测试集归属固定，且不依赖任何方法结果。

## 训练抽样

在每个客户端内部再次按前景面积分为四个等频层，使用种子 0–4 分层随机抽样。
每个种子的 `formal/train` 是完整正式训练集；不同方法必须读取同一 seed 目录。

## 目录

```text
shared/test/site_*/images,masks       # 固定官方测试集
shared/validation/site_*/images,masks # 保留但正式协议不用于选配置
seed_*/formal/train/site_*/images,masks
seed_*/selection.csv
manifest.json
audit.json
```

## 统计口径

- 训练 30 轮，每轮在固定测试集评估。
- Overall Dice 按客户端测试样本量加权。
- Paper EA = max_k |Dice_k - Overall Dice|。
- 每个方法使用其预注册完整配置范围和五个种子，按锁定的论文 Top-20 口径汇总。
"""
    (output / "README_PROTOCOL.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        if not args.overwrite:
            raise SystemExit(f"output exists: {output}")
        shutil.rmtree(output)

    for name in ARCHIVES.values():
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)

    records = {
        split: read_split(source, split)
        for split in ("train", "validation", "test")
    }
    assigned = {
        split: assign_clients(records[split], split_index)
        for split_index, split in enumerate(("train", "validation", "test"))
    }

    total_small = round(len(records["train"]) * 0.05)
    client_sizes = [len(assigned["train"][client]) for client in CLIENTS]
    sample_alloc = allocate_weighted(total_small, tuple(client_sizes))
    sample_counts = dict(zip(CLIENTS, sample_alloc))

    output.mkdir(parents=True)
    shared_rows = {}
    for split in ("validation", "test"):
        split_root = output / "shared" / split
        shared_rows[split] = materialize(
            source, split, assigned[split], split_root
        )
        write_csv(output / "shared" / f"{split}.csv", shared_rows[split])

    seed_manifest = {}
    selected_ids = {}
    for seed in SEEDS:
        selected = select_training(assigned["train"], seed, sample_counts)
        train_root = output / f"seed_{seed}" / "formal" / "train"
        rows = materialize(source, "train", selected, train_root)
        write_csv(output / f"seed_{seed}" / "selection.csv", rows)
        selected_ids[str(seed)] = {
            client: [item["id"] for item in selected[client]] for client in CLIENTS
        }
        seed_manifest[str(seed)] = {
            "sha256": selection_digest(selected),
            "clients": distribution(selected),
        }

    archive_hashes = {
        name: sha256(source / name) for name in ARCHIVES.values()
    }
    manifest = {
        "version": 1,
        "protocol": "flexfair-paper-style-isic2018-synthetic-federated-5pct-v1",
        "source": str(source),
        "task": "2d_skin_lesion_segmentation",
        "federation_type": "synthetic_non_iid_not_real_multicenter",
        "clients": list(CLIENTS),
        "partition_seed": PARTITION_SEED,
        "non_iid_matrix": NON_IID_MATRIX,
        "stratification": "mask_foreground_fraction_equal_frequency_quartiles",
        "official_counts": {split: len(value) for split, value in records.items()},
        "formal_training_ratio": 0.05,
        "formal_training_counts": sample_counts,
        "seeds": list(SEEDS),
        "test_policy": "all_official_test_fixed_across_methods_and_seeds",
        "validation_policy": "retained_for_audit_not_used_for_configuration_selection",
        "unused_training_policy": "excluded_not_validation_not_test",
        "client_distributions": {
            split: distribution(assigned[split])
            for split in ("train", "validation", "test")
        },
        "archive_sha256": archive_hashes,
        "seed_summaries": seed_manifest,
        "selected_ids": selected_ids,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    all_train_ids = {item["id"] for item in records["train"]}
    validation_ids = {item["id"] for item in records["validation"]}
    test_ids = {item["id"] for item in records["test"]}
    audit = {
        "paired_counts": {split: len(value) for split, value in records.items()},
        "official_split_overlap": {
            "train_validation": len(all_train_ids & validation_ids),
            "train_test": len(all_train_ids & test_ids),
            "validation_test": len(validation_ids & test_ids),
        },
        "all_seeds_have_130_training_pairs": all(
            sum(len(ids) for ids in clients.values()) == total_small
            for clients in selected_ids.values()
        ),
        "fixed_test_count": len(shared_rows["test"]),
        "fixed_validation_count": len(shared_rows["validation"]),
    }
    (output / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_readme(output, manifest)
    print(json.dumps({"output": str(output), **audit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
