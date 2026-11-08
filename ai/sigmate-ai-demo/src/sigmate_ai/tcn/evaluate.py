"""Evaluate a real checkpoint. No checkpoint means no metric file and no score."""

import argparse
import json
import sys
from pathlib import Path

DEMO_SRC = Path(__file__).resolve().parents[2]
if str(DEMO_SRC) not in sys.path:
    sys.path.insert(0, str(DEMO_SRC))

from sigmate_ai.tcn.dataset import load_manifest
from sigmate_ai.tcn.features import feature_matrix, load_contract, sliding_windows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="저장된 TCN 체크포인트가 있을 때만 평가합니다.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.checkpoint.is_file():
        print("체크포인트가 없습니다. 정확도를 계산하지 않습니다.", file=sys.stderr)
        return 2
    if not args.manifest.is_file():
        print("평가 매니페스트가 없습니다. 정확도를 계산하지 않습니다.", file=sys.stderr)
        return 2
    contract = load_contract(args.contract)
    try:
        import torch
    except ImportError:
        print("torch가 없습니다. 평가를 수행하지 않습니다.", file=sys.stderr)
        return 2
    from sigmate_ai.tcn.model import ExerciseTCN

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if payload.get("model_version") != contract["model_version"]:
        print("체크포인트의 model_version이 계약과 다릅니다.", file=sys.stderr)
        return 2
    rows = load_manifest(args.manifest, contract)
    labels = list(contract["labels"])
    xs = []
    ys = []
    split = payload.get("participant_split", {})
    for subject_id, label, sequence in rows:
        if split and split.get(subject_id) != "test":
            continue
        windows = sliding_windows(
            feature_matrix(sequence, contract),
            int(contract["window"]),
            int(contract["stride"]),
        )
        for window in windows:
            xs.append(torch.tensor(window, dtype=torch.float32))
            ys.append(labels.index(label))
    if not xs:
        print("test 분할 샘플이 없습니다. 정확도를 계산하지 않습니다.", file=sys.stderr)
        return 2
    model = ExerciseTCN(
        input_size=int(xs[0].shape[0]),
        channels=list(contract["channels"]),
        num_classes=len(labels),
        kernel_size=int(contract["kernel_size"]),
        dropout=float(contract["dropout"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    batch_x = torch.stack(xs)
    batch_y = torch.tensor(ys, dtype=torch.long)
    with torch.no_grad():
        logits = model(batch_x)[:, :, -1]
        loss = float(torch.nn.functional.cross_entropy(logits, batch_y).item())
        predicted = torch.argmax(logits, dim=1)
        correct = int((predicted == batch_y).sum().item())
    accuracy = correct / len(ys)
    result = {
        "model_version": contract["model_version"],
        "examples": len(ys),
        "correct": correct,
        "accuracy": accuracy,
        "cross_entropy": loss,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
