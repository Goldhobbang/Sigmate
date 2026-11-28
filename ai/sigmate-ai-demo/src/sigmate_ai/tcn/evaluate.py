"""Evaluate only the participants held out by the saved checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

DEMO_SRC = Path(__file__).resolve().parents[2]
if str(DEMO_SRC) not in sys.path:
    sys.path.insert(0, str(DEMO_SRC))

from sigmate_ai.tcn.dataset import build_windows, file_sha256, read_window_sources
from sigmate_ai.tcn.features import load_contract


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="체크포인트에 기록된 독립 테스트 참가자만 평가합니다.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if not args.checkpoint.is_file():
            raise ValueError("체크포인트가 없습니다.")
        if not args.manifest.is_file():
            raise ValueError("평가 매니페스트가 없습니다.")
        import torch

        from sigmate_ai.tcn.model import load_checkpoint

        contract = load_contract(args.contract)
        model, payload = load_checkpoint(args.checkpoint, contract)
        if payload.get("manifest_sha256") and payload["manifest_sha256"] != file_sha256(args.manifest):
            raise ValueError("학습에서 참가자를 분할한 매니페스트와 다릅니다.")
        metadata, rows = read_window_sources(args.manifest, contract)
        if metadata != payload.get("dataset_metadata", {}):
            raise ValueError("평가 데이터의 전처리 메타데이터가 체크포인트와 다릅니다.")
        split = payload.get("participant_split", {})
        if any(row["subject_id"] not in split for row in rows):
            raise ValueError("저장된 참가자 분할이 매니페스트와 다릅니다.")
        held_out = [row for row in rows if split.get(row["subject_id"]) == "test"]
        xs, ys = build_windows(args.manifest, held_out, contract)
        if not len(ys):
            raise ValueError("test 분할에 유효한 라벨 윈도우가 없습니다.")
        labels = contract["labels"]
        matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
        loss = 0.0
        with torch.inference_mode():
            for start in range(0, len(ys), 128):
                sl = slice(start, start + 128)
                logits = model(torch.from_numpy(xs[sl]))[:, :, -1]
                loss += torch.nn.functional.cross_entropy(logits, torch.from_numpy(ys[sl]), reduction="sum").item()
                np.add.at(matrix, (ys[sl], logits.argmax(dim=1).numpy()), 1)
        per_class = {}
        for index, label in enumerate(labels):
            tp = int(matrix[index, index])
            support = int(matrix[index].sum())
            predicted = int(matrix[:, index].sum())
            per_class[label] = {
                "precision": tp / predicted if predicted else 0.0,
                "recall": tp / support if support else 0.0,
                "f1": 2 * tp / (support + predicted) if support + predicted else 0.0,
                "support": support,
            }
        result = {
            "model_version": contract["model_version"],
            "examples": len(ys),
            "held_out_participants": len({row["subject_id"] for row in held_out}),
            "accuracy": float(matrix.trace()) / len(ys),
            "cross_entropy": loss / len(ys),
            "macro_f1": sum(item["f1"] for item in per_class.values()) / len(labels),
            "per_class": per_class,
            "matrix_labels": labels,
            "confusion_matrix": matrix.tolist(),
            "checkpoint_bytes": args.checkpoint.stat().st_size,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result))
    except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"평가 실패: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
