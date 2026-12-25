"""Metadata-only exclusions for bulk scans of drawing sources."""

from functools import cache
from pathlib import Path

from . import dataset

# Names that identify sealed sources stay out of the public repository.
RESTRICTED_NAMES = Path(__file__).resolve().parents[1] / "data/original_labels/restricted_names.txt"


@cache
def restricted_names():
    # A missing list is an error: a scan must not run without knowing what is sealed.
    return tuple(RESTRICTED_NAMES.read_text(encoding="utf-8").split())


def restricted_directory(path):
    parts = tuple(part.casefold().rstrip(" .") for part in Path(str(path).replace("\\", "/")).parts)
    if any(part in {"电厂真实图纸", "sealed"} or part.startswith(("test-s2", "test_s2", "sealed_", "sealed-"))
           or any(name in part for name in restricted_names())
           for part in parts):
        return True
    return any(
        (parent.casefold().endswith("_gemini") and (child == "05" or child.startswith(("05_", "05 ", "05-"))))
        or (parent == "电气图" and child == "仿真训练测试")
        for parent, child in zip(parts, parts[1:])
    )


class SourceExclusions:
    def __init__(self):
        # An unreadable registry is an error. Default scans must be able to establish what is sealed.
        registrations = [row for row in dataset.rows()
                         if row.get("split") == "sealed" or row.get("annotation") == "sealed_gold_pending"]
        self.paths = {Path(row["source"]).resolve() for row in registrations
                      if row.get("source") and not restricted_directory(row["source"])}
        self.digests = {row["sha256"] for row in registrations if row.get("sha256")}

    def excludes(self, path=None, *digests):
        if self.digests.intersection(digests):
            return True
        if not path:
            return False
        original = Path(path)
        if restricted_directory(original):
            return True
        resolved = original.resolve()
        return (restricted_directory(resolved) or resolved in self.paths
                or (original.is_file() and any(p.is_file() and original.samefile(p) for p in self.paths)))

    def files(self, root, pattern):
        root = Path(root)
        if self.excludes(root):
            return
        for directory, subdirectories, files in root.walk():
            subdirectories[:] = sorted(d for d in subdirectories if not self.excludes(directory / d))
            for name in sorted(files):
                path = directory / name
                if path.match(pattern) and not self.excludes(path):
                    yield path
