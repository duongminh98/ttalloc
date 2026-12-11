"""Gói trang demo và log GPU đã xuất thành một tệp ZIP mở được ngoại tuyến."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

DEMO = Path(__file__).resolve().parent
ASSETS = ("index.html", "style.css", "app.js", "README.md")


def package(out: Path, replay: Path) -> None:
    data = json.loads(replay.read_text(encoding="utf-8"))
    if data.get("schema") != 1 or data.get("alpha") != 0.4:
        raise ValueError("Cần log GPU theo định dạng demo ở quỹ 40%")
    for seed in data["seeds"]:
        if [run["method"] for run in seed["runs"]] != ["B2", "branch_six"]:
            raise ValueError("Log phải chứa cả DEER và bộ ước lượng")
        for run in seed["runs"]:
            rounds = run["rounds"]
            if not rounds or not all("decisions" in frame and "segments" in frame for frame in rounds):
                raise ValueError("Log thiếu quyết định hoặc văn bản theo vòng")
    if not data["seeds"]:
        raise ValueError("Log GPU chưa có seed")
    detail = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    benchmark = (DEMO / "replay-data.js").read_text(encoding="utf-8")
    with ZipFile(out, "w", compression=ZIP_DEFLATED) as bundle:
        for name in ASSETS:
            bundle.write(DEMO / name, name)
        bundle.writestr("replay-data.js", benchmark + f"\nglobalThis.defaultDetailedReplay = {detail};\n")
        bundle.writestr("demo-replay.json", detail + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    package(args.out, args.replay)


if __name__ == "__main__":
    main()
