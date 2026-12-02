"""
hand4 데이터셋(right/left/fist/palm) 생성 전용 스크립트 (학습은 하지 않음).
Roboflow 원본 -> 클래스 재매핑 -> hand4/images, hand4/labels, hand4/data.yaml

사용 예 (pose_gesture.py가 있는 폴더에서, 학습에 쓰는 conda 환경으로):
  pip install roboflow pyyaml
  python build_hand4.py                              # Roboflow에서 main 다운로드 후 생성
  python build_hand4.py --src old-hand-gestures-3    # 이미 받아 둔 폴더가 있으면 다운로드 생략
  python build_hand4.py --extras                     # left/right 보강 데이터셋(pointA, pointB)도 추가
"""
import argparse
import getpass
import os
import re
import shutil
import sys
from pathlib import Path

import yaml



TARGET = ["right", "left", "fist", "palm"]   # 0:오른쪽 1:왼쪽 2:주먹 3:손펴기

# aliases/drop의 키는 norm() 적용 형태(소문자, 영문/숫자만)
SOURCES = {
    "main": dict(workspace="object-detection-mb16y", project="old-hand-gestures-3", version=1,
                 aliases={"right": "right", "left": "left", "fist": "fist", "closedfist": "fist",
                          "palm": "palm", "openpalm": "palm"},
                 drop={"forward", "up"}, required=True),
    "pointA": dict(workspace="sok-cheapanha", project="hand-gesture-data", version=1,
                   aliases={"pointingleft": "left", "pointingright": "right"},
                   drop={"nothing", "pointingdown", "pointingup"}, required=False),
    "pointB": dict(workspace="object-detection-nqngc", project="gesture-detection-hq84c", version=1,
                   aliases={"pointleft": "left", "pointright": "right", "openpalm": "palm"},
                   drop={"hole", "peace", "rockon", "thumbsdown", "thumbsup"}, required=False),
}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def download(ws, proj, ver):
    try:
        from roboflow import Roboflow
    except ImportError:
        sys.exit("roboflow가 없습니다: pip install roboflow")
    key = os.environ.get("ROBOFLOW_API_KEY") or getpass.getpass("Roboflow API key: ")
    rf = Roboflow(api_key=key)
    return Path(rf.workspace(ws).project(proj).version(ver).download("yolov8").location)


def add_source(src: Path, dst: Path, name, aliases, drop, required):
    ycfg = src / "data.yaml"
    if not ycfg.exists():
        sys.exit(f"[{name}] {ycfg} 가 없습니다. 올바른 Roboflow(YOLOv8) 폴더인지 확인하세요.")
    names = yaml.safe_load(ycfg.read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    print(f"[{name}] 원본 클래스:", dict(enumerate(names)))

    id_map, unknown = {}, []
    for i, n in enumerate(names):
        k = norm(n)
        if k in drop:
            continue
        if k in aliases:
            id_map[i] = TARGET.index(aliases[k])
        else:
            unknown.append(n)
    if unknown:
        msg = f"[{name}] 매핑되지 않은 클래스: {unknown} -> SOURCES의 aliases(사용) 또는 drop(제외)에 추가하세요."
        if required:
            sys.exit(msg)
        print("경고:", msg, "(해당 클래스는 무시)")
    if required:
        missing = [t for t in TARGET if TARGET.index(t) not in id_map.values()]
        if missing:
            sys.exit(f"[{name}] 원본에 없는 클래스: {missing}")
    if not id_map:
        print(f"[{name}] 사용할 클래스가 없어 건너뜀")
        return

    stats = {}
    for sdir, out in {"train": "train", "valid": "val", "val": "val", "test": "test"}.items():
        img_dir, lbl_dir = src / sdir / "images", src / sdir / "labels"
        if not img_dir.exists():
            continue
        (dst / "images" / out).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / out).mkdir(parents=True, exist_ok=True)
        kept = dropped = 0
        for img in img_dir.iterdir():
            if not img.is_file():
                continue
            lbl = lbl_dir / (img.stem + ".txt")
            lines = []
            if lbl.exists():
                for ln in lbl.read_text().splitlines():
                    p = ln.split()
                    if len(p) >= 5 and int(float(p[0])) in id_map:
                        lines.append(" ".join([str(id_map[int(float(p[0]))])] + p[1:]))
            if not lines:
                dropped += 1
                continue
            stem = f"{name}_{img.stem}"
            shutil.copy2(img, dst / "images" / out / f"{stem}{img.suffix}")
            (dst / "labels" / out / f"{stem}.txt").write_text("\n".join(lines))
            kept += 1
        stats[out] = (kept, dropped)
    print(f"[{name}] 결과 (유지, 버림):", stats)


def write_yaml(dst: Path):
    data = {"path": str(dst.resolve()), "train": "images/train", "val": "images/val",
            "names": dict(enumerate(TARGET))}
    if (dst / "images" / "test").exists():
        data["test"] = "images/test"
    (dst / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    for s in ("train", "val", "test"):
        d = dst / "labels" / s
        if not d.exists():
            continue
        cnt = {n: 0 for n in TARGET}
        for f in d.glob("*.txt"):
            for ln in f.read_text().splitlines():
                if ln.strip():
                    cnt[TARGET[int(ln.split()[0])]] += 1
        print(f"클래스별 박스 수 [{s}]:", cnt)
    return dst / "data.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hand4", help="생성할 폴더 (기본: 현재 폴더의 hand4)")
    ap.add_argument("--src", default=None, help="이미 받아 둔 main Roboflow 폴더 (지정하면 다운로드 생략)")
    ap.add_argument("--extras", action="store_true", help="pointA, pointB 보강 데이터셋도 추가")
    a = ap.parse_args()

    dst = Path(a.out)
    if dst.exists():
        print(f"기존 {dst.resolve()} 삭제 후 다시 만듭니다.")
        shutil.rmtree(dst)

    s = SOURCES["main"]
    src = Path(a.src) if a.src else download(s["workspace"], s["project"], s["version"])
    add_source(src, dst, "main", s["aliases"], s["drop"], s["required"])

    if a.extras:
        for name in ("pointA", "pointB"):
            s = SOURCES[name]
            try:
                src = download(s["workspace"], s["project"], s["version"])
            except Exception as e:
                print(f"[{name}] 다운로드 실패, 건너뜀: {e}")
                continue
            add_source(src, dst, name, s["aliases"], s["drop"], s["required"])

    if not (dst / "images" / "train").exists():
        sys.exit("학습 이미지가 하나도 만들어지지 않았습니다. 위 로그의 클래스 매핑을 확인하세요.")
    y = write_yaml(dst)
    print(f"\n✅ 생성 완료: {y.resolve()}")
    print(f"   extract 실행 시: --root {dst.resolve()}")


if __name__ == "__main__":
    main()
