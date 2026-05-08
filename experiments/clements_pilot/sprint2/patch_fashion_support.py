"""Patch Nandi-side mnist_classification.py + task_recovery_pilot/run.py
to add Fashion-MNIST support without bulk-overwriting the diverged files.

Only the minimal Fashion-relevant changes are made:
  1. Add _resolve_dataset_cls() helper to mnist_classification.py
  2. Add dataset_kind param to load_mnist_subset / load_mnist_test_val_split
  3. Wire dataset_kind from task config into run.py call site

Idempotent — re-running detects sentinel and exits.
"""
from __future__ import annotations
import argparse
from pathlib import Path

SENTINEL = "_resolve_dataset_cls"

PATCHES_TASKS = [
    # 1. Insert _resolve_dataset_cls helper just before load_mnist_subset.
    {
        "name": "resolve-dataset-cls-helper",
        "old": (
            "def load_mnist_subset(\n"
            "    root: str | Path,\n"
            "    *,\n"
            "    train: bool,\n"
            "    n_samples: int | None,\n"
            "    seed: int = 0,\n"
            ") -> MNISTSubset:\n"
            "    \"\"\"Load MNIST and return a deterministic random subset.\n\n"
            "    `root` is the torchvision-style root (so MNIST raw files live at\n"
            "    `root/MNIST/raw/*`). No download is attempted.\n"
            "    \"\"\"\n"
            "    from torchvision.datasets import MNIST\n"
            "    from torchvision import transforms\n\n"
            "    ds = MNIST(\n"
            "        root=str(root),\n"
            "        train=train,\n"
            "        download=False,\n"
            "        transform=transforms.ToTensor(),\n"
            "    )\n"
        ),
        "new": (
            "def _resolve_dataset_cls(kind: str):\n"
            "    \"\"\"Map dataset kind → torchvision class. Sprint 2 Fashion support.\"\"\"\n"
            "    k = kind.lower()\n"
            "    if k in (\"mnist\",):\n"
            "        from torchvision.datasets import MNIST\n"
            "        return MNIST\n"
            "    if k in (\"fashion_mnist\", \"fashionmnist\", \"fashion-mnist\", \"fmnist\"):\n"
            "        from torchvision.datasets import FashionMNIST\n"
            "        return FashionMNIST\n"
            "    raise ValueError(\n"
            "        f\"unknown dataset kind {kind!r}; expected 'mnist' or 'fashion_mnist'\"\n"
            "    )\n\n\n"
            "def load_mnist_subset(\n"
            "    root: str | Path,\n"
            "    *,\n"
            "    train: bool,\n"
            "    n_samples: int | None,\n"
            "    seed: int = 0,\n"
            "    dataset_kind: str = \"mnist\",\n"
            ") -> MNISTSubset:\n"
            "    \"\"\"Load MNIST or FashionMNIST and return a deterministic random subset.\n\n"
            "    `root` is the torchvision-style root. No download is attempted.\n"
            "    \"\"\"\n"
            "    ds_cls = _resolve_dataset_cls(dataset_kind)\n"
            "    from torchvision import transforms\n\n"
            "    ds = ds_cls(\n"
            "        root=str(root),\n"
            "        train=train,\n"
            "        download=False,\n"
            "        transform=transforms.ToTensor(),\n"
            "    )\n"
        ),
    },
    # 2. Patch load_mnist_test_val_split similarly.
    {
        "name": "test-val-split-fashion",
        "old": (
            "def load_mnist_test_val_split(\n"
            "    root: str | Path,\n"
            "    *,\n"
            "    test_n: int,\n"
            "    val_n: int,\n"
            "    seed: int = 0,\n"
            ") -> tuple[MNISTSubset, MNISTSubset]:\n"
            "    \"\"\"Load MNIST test split and return disjoint (test, val) subsets.\n\n"
            "    The test subset is the SAME first `test_n` samples that\n"
            "    `load_mnist_subset(train=False, n_samples=test_n, seed=seed)` returns\n"
            "    — so a pretrain run using load_mnist_subset and a deployment run\n"
            "    using this split see the same oracle test set. The val subset is\n"
            "    the next `val_n` samples in the shuffled order (disjoint from test).\n"
            "    \"\"\"\n"
            "    from torchvision.datasets import MNIST\n"
            "    from torchvision import transforms\n\n"
            "    ds = MNIST(\n"
            "        root=str(root),\n"
            "        train=False,\n"
            "        download=False,\n"
            "        transform=transforms.ToTensor(),\n"
            "    )\n"
        ),
        "new": (
            "def load_mnist_test_val_split(\n"
            "    root: str | Path,\n"
            "    *,\n"
            "    test_n: int,\n"
            "    val_n: int,\n"
            "    seed: int = 0,\n"
            "    dataset_kind: str = \"mnist\",\n"
            ") -> tuple[MNISTSubset, MNISTSubset]:\n"
            "    \"\"\"Load MNIST or FashionMNIST test split, return disjoint (test, val).\"\"\"\n"
            "    ds_cls = _resolve_dataset_cls(dataset_kind)\n"
            "    from torchvision import transforms\n\n"
            "    ds = ds_cls(\n"
            "        root=str(root),\n"
            "        train=False,\n"
            "        download=False,\n"
            "        transform=transforms.ToTensor(),\n"
            "    )\n"
        ),
    },
    # 3. Update error message in test-val-split.
    {
        "name": "test-val-error-msg",
        "old": (
            "    if test_n + val_n > n_total:\n"
            "        raise ValueError(\n"
            "            f\"test_n+val_n={test_n+val_n} exceeds MNIST test size {n_total}\"\n"
            "        )\n"
        ),
        "new": (
            "    if test_n + val_n > n_total:\n"
            "        raise ValueError(\n"
            "            f\"test_n+val_n={test_n+val_n} exceeds {dataset_kind} test size {n_total}\"\n"
            "        )\n"
        ),
    },
]

PATCHES_RUN = [
    # Wire dataset_kind from config → load_mnist_test_val_split.
    {
        "name": "run-pass-dataset-kind",
        "old": (
            "    test_data, val_data = load_mnist_test_val_split(\n"
            "        task_cfg[\"dataset_root\"],\n"
            "        test_n=int(task_cfg[\"test_n\"]),\n"
            "        val_n=int(task_cfg.get(\"val_n\", 200)),\n"
            "        seed=pretrain_seed,\n"
            "    )\n"
        ),
        "new": (
            "    test_data, val_data = load_mnist_test_val_split(\n"
            "        task_cfg[\"dataset_root\"],\n"
            "        test_n=int(task_cfg[\"test_n\"]),\n"
            "        val_n=int(task_cfg.get(\"val_n\", 200)),\n"
            "        seed=pretrain_seed,\n"
            "        dataset_kind=str(task_cfg.get(\"dataset\", \"mnist\")),\n"
            "    )\n"
        ),
    },
]


def _apply(text: str, patches, label: str) -> str:
    n = 0
    for p in patches:
        if p["old"] not in text:
            raise RuntimeError(f"[{label}] patch {p['name']!r}: anchor not found.")
        if text.count(p["old"]) > 1:
            raise RuntimeError(f"[{label}] patch {p['name']!r}: anchor matches multiple times.")
        text = text.replace(p["old"], p["new"], 1)
        n += 1
        print(f"  [{n}/{len(patches)}] {label}: {p['name']}")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path,
                    default=Path("src/tasks/mnist_classification.py"))
    ap.add_argument("--run", type=Path,
                    default=Path("experiments/task_recovery_pilot/run.py"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    tasks_text = args.tasks.read_text()
    if SENTINEL in tasks_text:
        print(f"[OK] Fashion patches already present in {args.tasks}; nothing to do.")
        return

    new_tasks = _apply(tasks_text, PATCHES_TASKS, label="tasks")
    new_run = _apply(args.run.read_text(), PATCHES_RUN, label="run")

    if args.dry_run:
        print("[DRY-RUN] no write performed.")
        return
    args.tasks.write_text(new_tasks)
    args.run.write_text(new_run)
    print(f"[DONE] patched {args.tasks} and {args.run}.")


if __name__ == "__main__":
    main()
