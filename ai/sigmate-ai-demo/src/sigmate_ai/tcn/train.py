"""Train and select a TCN checkpoint on participant-disjoint validation data."""

import argparse
import json
import math
import random
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

DEMO_SRC = Path(__file__).resolve().parents[2]
if str(DEMO_SRC) not in sys.path:
    sys.path.insert(0, str(DEMO_SRC))

from sigmate_ai.tcn.dataset import SPLITS, build_windows, file_sha256, read_window_sources, split_subjects
from sigmate_ai.tcn.features import input_size, load_contract


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="참가자 분할로 TCN을 학습하고 최저 검증 손실 가중치를 저장합니다.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    return parser.parse_args(argv)


def _run(args, contract, metadata, rows, assignment) -> None:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from sigmate_ai.tcn.model import ExerciseTCN

    settings = {
        "seed": 7, "epochs": 5, "batch_size": 16, "lr": 1e-3,
        "scheduler_patience": 3, "early_stop_patience": 10,
        **contract.get("training", {}),
    }
    for key in ("seed", "epochs", "batch_size", "lr"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    if settings["epochs"] <= 0 or settings["batch_size"] <= 0 or not 0 < settings["lr"] < math.inf:
        raise ValueError("epochs, batch-size, lr은 양수여야 합니다.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("설치된 PyTorch에서 CUDA를 사용할 수 없습니다.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    loaders = {}
    for name in SPLITS[:2]:
        group = [row for row in rows if assignment[row["subject_id"]] == name]
        xs, ys = build_windows(args.manifest, group, contract)
        if not len(ys):
            raise ValueError(f"{name} 분할에 유효한 라벨 윈도우가 없습니다.")
        missing = set(range(len(contract["labels"]))) - set(ys.tolist())
        if missing and contract["label_scope"] == "frame":
            names = ", ".join(contract["labels"][index] for index in sorted(missing))
            raise ValueError(f"{name} 분할에 단계 라벨이 부족합니다: {names}")
        loaders[name] = DataLoader(
            TensorDataset(torch.from_numpy(xs), torch.from_numpy(ys)),
            batch_size=settings["batch_size"],
            shuffle=name == "train",
            generator=torch.Generator().manual_seed(seed),
        )

    model = ExerciseTCN.from_contract(contract).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=settings["scheduler_patience"])
    criterion = torch.nn.CrossEntropyLoss()
    history = []
    best_loss = math.inf
    best_state = None
    best_epoch = 0
    print(f"device={device}")
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total = 0.0
        for batch_x, batch_y in loaders["train"]:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_x)[:, :, -1], batch_y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch_y)
        train_loss = total / len(loaders["train"].dataset)
        model.eval()
        total, correct = 0.0, 0
        with torch.inference_mode():
            for batch_x, batch_y in loaders["validation"]:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits = model(batch_x)[:, :, -1]
                total += criterion(logits, batch_y).item() * len(batch_y)
                correct += (logits.argmax(dim=1) == batch_y).sum().item()
        validation_size = len(loaders["validation"].dataset)
        val_loss = total / validation_size
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise ValueError("학습 또는 검증 손실이 유한하지 않습니다.")
        record = dict(epoch=epoch, train_loss=train_loss, validation_loss=val_loss,
                      validation_accuracy=correct / validation_size, lr=optimizer.param_groups[0]["lr"])
        history.append(record)
        print(json.dumps(record))
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        scheduler.step(val_loss)
        if epoch - best_epoch >= settings["early_stop_patience"]:
            break
    checkpoint = {
        "architecture": "ExerciseTCN",
        "model_version": contract["model_version"],
        "contract": contract,
        "input_size": input_size(contract),
        "state_dict": best_state,
        "label_to_index": {label: index for index, label in enumerate(contract["labels"])},
        "split_seed": seed,
        "participant_split": assignment,
        "manifest_sha256": file_sha256(args.manifest),
        "dataset_metadata": metadata,
        "torch_version": str(torch.__version__),
        "training": settings,
        "validation": history[best_epoch - 1],
        "history": history,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.out.parent, delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        torch.save(checkpoint, staged)
        staged.replace(args.out)
    finally:
        staged.unlink(missing_ok=True)
    args.out.with_suffix(".history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    _plot_history(args.out.with_suffix(".loss.png"), history)


def _plot_history(path: Path, history: list[dict]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure()
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    epochs = [row["epoch"] for row in history]
    axes.plot(epochs, [row["train_loss"] for row in history], label="Train")
    axes.plot(epochs, [row["validation_loss"] for row in history], label="Validation")
    axes.set(xlabel="Epoch", ylabel="Cross-entropy")
    axes.legend()
    figure.savefig(path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.manifest.is_file():
        print("라벨 매니페스트가 없습니다. 학습을 시작하지 않습니다.", file=sys.stderr)
        return 2
    try:
        if args.out.suffix != ".pt" or args.out.exists():
            raise ValueError("사용하지 않은 .pt 출력 경로를 지정하세요.")
        contract = load_contract(args.contract)
        if contract["status"] != "untrained":
            raise ValueError("학습에는 status=untrained 설정이 필요합니다.")
        seed = args.seed if args.seed is not None else contract.get("training", {}).get("seed", 7)
        metadata, rows = read_window_sources(args.manifest, contract)
        assignment = split_subjects(
            [row["subject_id"] for row in rows], seed=seed,
            train_ratio=contract["split"]["train"], validation_ratio=contract["split"]["validation"],
        )
        _run(args, contract, metadata, rows, assignment)
    except (ImportError, OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        print(f"학습 실패: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
