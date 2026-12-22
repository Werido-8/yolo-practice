"""Device-class IDs and source references shared by the GB/T preparation tools."""

import csv
from dataclasses import dataclass
from pathlib import Path


CATALOG = Path("data/symbol_catalog.csv")
STANDARD_FILES = {"GB/T 4728.6-2022": "GB_T 4728.6-2022*.pdf",
                  "GB/T 4728.7-2022": "GB_T 4728.7-2022*.pdf"}


@dataclass(frozen=True)
class CatalogEntry:
    class_id: int
    class_name: str
    standard: str
    physical_page: int | None
    symbol_id: str
    name: str
    variant: str
    train: bool
    deferred_reason: str
    source_kind: str
    figure: int | None
    crop: tuple[int, int, int, int] | None


def load_catalog(path=CATALOG):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        entries = []
        for row in csv.DictReader(stream):
            if row["train"] not in {"yes", "no"}:
                raise ValueError(f"Unknown training disposition for {row['symbol_id']}")
            crop = tuple(map(int, row["crop"].split())) if row["crop"] else None
            entries.append(CatalogEntry(
                int(row["class_id"]), row["class_name"], row["standard"],
                int(row["physical_page"]) if row["physical_page"] else None,
                row["symbol_id"], row["name"], row["variant"], row["train"] == "yes",
                row["deferred_reason"], row["source_kind"],
                int(row["figure"]) if row["figure"] else None, crop,
            ))

    classes = {}
    keys = set()
    for entry in entries:
        key = (entry.standard, entry.symbol_id)
        if not entry.symbol_id or key in keys:
            raise ValueError(f"Missing or duplicate symbol reference: {key}")
        keys.add(key)
        if classes.setdefault(entry.class_id, entry.class_name) != entry.class_name:
            raise ValueError(f"Multiple names for class {entry.class_id}")
        if entry.train == bool(entry.deferred_reason):
            raise ValueError(f"Inconsistent training disposition for {key}")
        if entry.source_kind == "standard_pdf":
            if entry.standard not in STANDARD_FILES or not entry.physical_page:
                raise ValueError(f"Missing standard page for {key}")
        elif entry.source_kind in {"user_figure", "textbook_clip"}:
            if (not entry.physical_page or entry.crop is None or len(entry.crop) != 4
                    or min(entry.crop) < 0 or entry.crop[0] >= entry.crop[2]
                    or entry.crop[1] >= entry.crop[3]):
                raise ValueError(f"Invalid crop for {key}")
            if entry.source_kind == "user_figure" and entry.figure not in {35, 36, 37, 38}:
                raise ValueError(f"Unknown transformer table image for {key}")
        elif entry.source_kind != "reference" or entry.train:
            raise ValueError(f"Invalid source for {key}")
    if len(set(classes.values())) != len(classes) or sorted(classes) != list(range(len(classes))):
        raise ValueError("Catalog classes must use unique names and contiguous IDs")
    training_names(entries)
    return entries


def training_names(entries):
    active = {entry.class_id: entry.class_name for entry in entries if entry.train}
    if not active or sorted(active) != list(range(len(active))):
        raise ValueError("Training classes must form a contiguous prefix of the catalog IDs")
    return [active[class_id] for class_id in range(len(active))]
