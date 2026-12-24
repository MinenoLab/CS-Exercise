"""画面テスト・計測で生成する成果物の出力先．"""
from pathlib import Path


def artifact_dir(name: str) -> Path:
    directory = Path(__file__).resolve().parents[1] / "artifacts" / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory
