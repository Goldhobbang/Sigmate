"""Train an ExerciseTCN from a real manifest. Missing labels produce no checkpoint."""

import argparse
import sys
from pathlib import Path

DEMO_SRC = Path(__file__).resolve().parents[2]
if str(DEMO_SRC) not in sys.path:
    sys.path.insert(0, str(DEMO_SRC))

from sigmate_ai.tcn.dataset import load_manifest, split_subjects
from sigmate_ai.tcn.features import feature_matrix, load_contract, sliding_windows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="라벨 매니페스트가 있을 때만 TCN을 학습합니다.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.manifest.is_file():
        print(
            "라벨 매니페스트가 없습니다. 학습을 시작하지 않으며 체크포인트를 만들지 않습니다.",
            file=sys.stderr,
        )
        return 2
    contract = load_contract(args.contract)
    if contract.get("status") == "trained":
        print("이미 trained로 표시된 계약입니다. 새 학습 계약은 status=untrained 여야 합니다.", file=sys.stderr)
        return 2
    try:
        rows = load_manifest(args.manifest, contract)
    except (OSError, ValueError) as exc:
        print(f"매니페스트를 사용할 수 없습니다: {exc}", file=sys.stderr)
        return 2
    try:
        assignment = split_subjects([row[0] for row in rows], seed=args.seed)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        print("torch가 없습니다. requirements-train.txt 설치 없이 학습할 수 없습니다.", file=sys.stderr)
        return 2

    from sigmate_ai.tcn.model import ExerciseTCN

    labels = list(contract["labels"])
    grouped: dict[str, list[tuple[torch.Tensor, int]]] = {"train": [], "validation": [], "test": []}
    for subject_id, label, sequence in rows:
        features = feature_matrix(sequence, contract)
        windows = sliding_windows(features, int(contract["window"]), int(contract["stride"]))
        if len(windows) == 0:
            continue
        target = labels.index(label)
        for window in windows:
            grouped[assignment[subject_id]].append(
                (torch.tensor(window, dtype=torch.float32), target)
            )
    if any(len(grouped[name]) == 0 for name in grouped):
        print("분할 후 빈 구간이 있어 학습하지 않습니다. 체크포인트를 만들지 않습니다.", file=sys.stderr)
        return 2

    def loader(name: str, shuffle: bool):
        xs = torch.stack([item[0] for item in grouped[name]])
        ys = torch.tensor([item[1] for item in grouped[name]], dtype=torch.long)
        return DataLoader(TensorDataset(xs, ys), batch_size=args.batch_size, shuffle=shuffle)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    model = ExerciseTCN(
        input_size=int(grouped["train"][0][0].shape[0]),
        channels=list(contract["channels"]),
        num_classes=len(labels),
        kernel_size=int(contract["kernel_size"]),
        dropout=float(contract["dropout"]),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    train_loader = loader("train", True)
    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        seen = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)[:, :, -1]
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()
            total += float(loss.item())
            seen += 1
        print(f"epoch={epoch + 1} mean_train_loss={total / seen:.6f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_version": contract["model_version"],
            "contract": contract,
            "state_dict": model.state_dict(),
            "label_to_index": {label: index for index, label in enumerate(labels)},
            "split_seed": args.seed,
            "participant_split": assignment,
        },
        args.out,
    )
    print(f"checkpoint={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
