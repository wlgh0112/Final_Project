"""
손 키포인트(포즈 추정) 기반 제스처 인식 파이프라인

흐름:
  1) train-pose : YOLO-pose를 Ultralytics Hand Keypoints 데이터셋(21개 키포인트)으로 학습
  2) extract    : hand4 데이터셋(라벨 있는 이미지)에서 키포인트를 뽑아 특징 벡터로 저장
  3) train-clf  : 키포인트 특징 -> 제스처 분류기(MLP) 학습, 검증 결과 출력
  4) infer      : 웹캠에서 [포즈 모델 -> 분류기 -> 연속 프레임 안정화] 실행

사용 예:
  python pose_gesture.py train-pose --epochs 100
  python pose_gesture.py extract --root hand4 --pose runs/pose/train/weights/best.pt
  python pose_gesture.py train-clf --npz hand_feats.npz --out gesture_clf.joblib
  python pose_gesture.py infer --pose runs/pose/train/weights/best.pt --clf gesture_clf.joblib
"""
import argparse
from collections import Counter, deque
from pathlib import Path

import numpy as np
import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TIPS = [4, 8, 12, 16, 20]   # 엄지~새끼 손끝 (MediaPipe/Ultralytics 21점 규약)

# 클래스별 기본 임계값: 해당 클래스 확률이 이 값 이상이면 그 클래스로 인식.
# 명령줄 --class-thr 로 덮어쓸 수 있고, 여기에 없는 클래스는 --thr 값을 씁니다.
DEFAULT_CLASS_THR = {"right": 0.45, "left": 0.45, "palm": 0.6, "fist": 0.2}


# ───────────────────────── 특징 추출 ─────────────────────────
def kpts_to_feat(k):
    """(21, 2) 픽셀 좌표 -> 특징 벡터.
    손목 기준 이동 + 손 크기로 스케일 정규화. 회전은 일부러 정규화하지 않음
    (left/right 같은 '방향' 제스처를 구분해야 하므로)."""
    k = np.asarray(k, dtype=np.float32)
    rel = k - k[0]
    scale = max(np.linalg.norm(k[9] - k[0]),      # 손목 -> 중지 뿌리
                np.linalg.norm(k[5] - k[17])) + 1e-6   # 검지 뿌리 <-> 새끼 뿌리(손바닥 폭)
    rel = rel / scale
    tips = np.linalg.norm(rel[TIPS], axis=1)      # 손끝-손목 거리 (손가락이 펴졌는지)
    return np.concatenate([rel[1:].ravel(), tips]).astype(np.float32)


def iou_xyxy(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def yolo_to_xyxy(cx, cy, w, h, W, H):
    return ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)


def load_names(root: Path):
    cfg = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    n = cfg["names"]
    return [n[k] for k in sorted(n, key=int)] if isinstance(n, dict) else list(n)


def balance(X, y, seed=0):
    """소수 클래스를 복제해서 클래스 수를 맞춤 (train 전용)."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    target = counts.max()
    idx = []
    for c in classes:
        ci = np.where(y == c)[0]
        idx.append(ci)
        if len(ci) < target:
            idx.append(rng.choice(ci, target - len(ci), replace=True))
    idx = np.concatenate(idx)
    return X[idx], y[idx]


def pick_device(arg="auto"):
    """GPU가 있으면 GPU(0), 없으면 CPU. 어떤 장치를 쓰는지 항상 출력."""
    if arg not in (None, "auto"):
        print(f"장치: {arg} (사용자 지정)")
        return arg
    import torch
    if torch.cuda.is_available():
        print(f"장치: GPU 0 ({torch.cuda.get_device_name(0)})")
        return 0
    print("⚠ GPU를 찾지 못해 CPU로 실행합니다. torch가 CPU 전용 빌드일 수 있습니다.")
    print('  확인: python -c "import torch; print(torch.__version__, torch.cuda.is_available())"')
    return "cpu"


def parse_class_thr(items, names, default):
    """['fist=0.4', 'left=0.5,right=0.5'] -> {클래스: 임계값}. 기본은 DEFAULT_CLASS_THR, 거기에도 없으면 default."""
    thr = {n: float(DEFAULT_CLASS_THR.get(n, default)) for n in names}
    for item in items or []:
        for tok in str(item).split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise SystemExit(f"--class-thr 형식 오류: '{tok}' (예: fist=0.4)")
            k, v = tok.split("=", 1)
            k = k.strip()
            if k not in thr:
                raise SystemExit(f"--class-thr: 알 수 없는 클래스 '{k}' (가능: {names})")
            try:
                val = float(v)
            except ValueError:
                raise SystemExit(f"--class-thr: '{tok}'의 값이 숫자가 아닙니다")
            if not 0.0 < val <= 1.0:
                raise SystemExit(f"--class-thr: {k}의 값은 0~1 사이여야 합니다 (입력: {val})")
            thr[k] = val
    return thr


def decide_label(proba, names, thr):
    """클래스별 임계값을 넘은 후보 중 확률이 가장 높은 것을 선택. 없으면 ('unknown', 최대확률)."""
    cands = [(float(q), n) for n, q in zip(names, proba) if q >= thr[n]]
    if not cands:
        return "unknown", float(max(proba))
    q, n = max(cands)
    return n, q


def open_capture(src):
    """웹캠 번호('0','1',...) 또는 영상 파일/스트림 주소를 연다. 실패하면 None.
    Windows에서는 DSHOW -> MSMF -> 기본 순으로 시도한다."""
    import sys
    import cv2
    s = str(src)
    if s.isdigit():
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        for b in backends:
            cap = cv2.VideoCapture(int(s), b)
            if cap.isOpened():
                return cap
            cap.release()
        return None
    cap = cv2.VideoCapture(s)
    if cap.isOpened():
        return cap
    cap.release()
    return None


NO_CAM_MSG = """❌ 카메라(또는 영상)를 열 수 없습니다.
   - 웹캠이 연결돼 있는지 확인하세요. 데스크톱 PC에는 웹캠이 없을 수 있습니다.
   - 다른 프로그램(Zoom, Teams, 카메라 앱 등)이 카메라를 쓰고 있으면 종료하세요.
   - Windows 설정 > 개인 정보 및 보안 > 카메라에서 '데스크톱 앱이 카메라에 액세스하도록 허용'을 켜세요.
   - 카메라가 여러 개면 --cam 1, --cam 2 처럼 번호를 바꿔 보세요.
   - 웹캠이 없으면 영상 파일(--cam test.mp4)이나 스마트폰 웹캠 앱(DroidCam, Iriun 등)의 주소를 쓸 수 있습니다."""

HEADLESS_MSG = """❌ 이 OpenCV는 화면 표시(imshow)를 지원하지 않는 'headless' 빌드입니다. 아래로 교체하세요.
   pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
   pip install "opencv-python==4.11.0.86" """


# ───────────────────────── 1) 포즈 모델 학습 ─────────────────────────
def cmd_train_pose(a):
    from ultralytics import YOLO
    dev = pick_device(a.device)
    print(f"베이스 모델: {a.base}")
    model = YOLO(a.base)   # 사전학습 포즈 모델에서 전이학습
    kw = dict(data="hand-keypoints.yaml", epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=dev,
              patience=a.patience,          # 개선이 N에폭 없으면 조기 종료
              workers=a.workers,            # 데이터 로딩 프로세스 수
              fraction=a.fraction,          # 학습 데이터 사용 비율 (1.0=전부)
              plots=not a.no_plots)
    if a.cache != "none":
        kw["cache"] = a.cache             # ram | disk : 이미지 디코딩/리사이즈 반복 제거
    if a.project:
        kw["project"] = a.project         # 예: 코랩에서 /content/drive/MyDrive/hand_runs (세션 끊겨도 보존)
    if a.name:
        kw["name"] = a.name
    if a.no_val:
        kw["val"] = False                 # 에폭마다 검증 생략 (마지막에만) -> 최고 모델 선택은 안 됨
    print("학습 설정:", kw)
    model.train(**kw)


# ───────────────────────── 2) 키포인트 특징 추출 ─────────────────────────
def cmd_extract(a):
    from ultralytics import YOLO
    root = Path(a.root)
    names = load_names(root)
    dev = pick_device(a.device)
    model = YOLO(a.pose)
    X, y, split = [], [], []
    tot, hit = Counter(), Counter()

    for sp in ("train", "val", "test"):
        img_dir, lbl_dir = root / "images" / sp, root / "labels" / sp
        if not img_dir.exists():
            continue
        # 주의: 경로 '리스트'를 넘기면 Ultralytics가 전체 이미지를 한꺼번에 메모리에 올려 하나의 거대한
        # 배치로 추론하므로 GPU/RAM이 터진다. 폴더 경로를 넘기면 batch 단위로 스트리밍 처리한다.
        n_img = 0
        for r in model.predict(str(img_dir), stream=True, verbose=False, imgsz=a.imgsz,
                               conf=a.conf, device=dev, batch=a.batch):
            n_img += 1
            if n_img % 2000 == 0:
                print(f"  [{sp}] {n_img}장 처리 중...")
            lbl = lbl_dir / (Path(r.path).stem + ".txt")
            if not lbl.exists():
                continue
            H, W = r.orig_shape
            has_det = r.boxes is not None and len(r.boxes) > 0 and r.keypoints is not None
            det = r.boxes.xyxy.cpu().numpy() if has_det else None
            kp = r.keypoints.xy.cpu().numpy() if has_det else None
            for ln in lbl.read_text().splitlines():
                p = ln.split()
                if len(p) < 5:
                    continue
                H, W = r.orig_shape
                has_det = r.boxes is not None and len(r.boxes) > 0 and r.keypoints is not None
                det = r.boxes.xyxy.cpu().numpy() if has_det else None
                kp = r.keypoints.xy.cpu().numpy() if has_det else None
                for ln in lbl.read_text().splitlines():
                    p = ln.split()
                    if len(p) < 5:
                        continue
                    c = int(float(p[0]))
                    gt = yolo_to_xyxy(*map(float, p[1:5]), W, H)
                    tot[names[c]] += 1
                    if not has_det:
                        continue
                    ious = [iou_xyxy(gt, d) for d in det]
                    j = int(np.argmax(ious))
                    if ious[j] < a.iou:
                        continue
                    X.append(kpts_to_feat(kp[j]))
                    y.append(c)
                    split.append(sp)
                    hit[names[c]] += 1
        print(f"[{sp}] 처리 완료")

    print("\n클래스별 키포인트 추출 성공률 (성공/전체):")
    for n in names:
        print(f"  {n:<8} {hit[n]:>6}/{tot[n]:<6} ({hit[n] / max(tot[n], 1):.0%})")
    np.savez(a.out, X=np.array(X), y=np.array(y), split=np.array(split), names=np.array(names))
    print(f"저장: {a.out}  (샘플 {len(X)}개)")


# ───────────────────────── 3) 분류기 학습 ─────────────────────────
def cmd_train_clf(a):
    import joblib
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = np.load(a.npz)
    X, y, split, names = d["X"], d["y"], d["split"], [str(n) for n in d["names"]]
    tr, va = split == "train", split == "val"
    Xtr, ytr = balance(X[tr], y[tr])
    clf = make_pipeline(StandardScaler(),
                        MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600,
                                      early_stopping=len(Xtr) >= 200, random_state=0))   # 샘플이 너무 적으면 early_stopping 불가
    clf.fit(Xtr, ytr)
    if va.any():
        pred = clf.predict(X[va])
        labels = list(range(len(names)))
        print(classification_report(y[va], pred, labels=labels, target_names=names, zero_division=0))
        print("혼동 행렬 (행=정답, 열=예측):")
        print(confusion_matrix(y[va], pred, labels=labels))
        # 클래스별 추천 임계값: val에서 '그 클래스라고 판정한 것 중 맞은 비율(정밀도)'이 90% 이상이 되는 최소 확률
        P = clf.predict_proba(X[va])
        rec = []
        for k, n in enumerate(names):
            is_k = y[va] == k
            best = None
            for t in np.arange(0.05, 0.951, 0.05):
                sel = P[:, k] >= t
                if sel.sum() >= 5 and is_k[sel].mean() >= 0.9:
                    best = round(float(t), 2)
                    break
            rec.append(f"{n}={best}" if best else f"{n}=(90% 달성 불가)")
        print("\n추천 임계값 (val 정밀도 90% 기준, hand4 데이터 기준이라 웹캠에서는 조정 필요):")
        print("  --class-thr " + " ".join(rec))
    else:
        print("val 샘플이 없어 검증을 건너뜀")
    joblib.dump({"clf": clf, "names": names}, a.out)
    print(f"저장: {a.out}")


# ───────────────────────── 4) 웹캠 추론 ─────────────────────────
def cmd_infer(a):
    import cv2
    import joblib
    from ultralytics import YOLO

    pack = joblib.load(a.clf)
    clf, names = pack["clf"], pack["names"]
    dev = pick_device(a.device)
    pose = YOLO(a.pose)
    hist = deque(maxlen=a.stable)
    cap = open_capture(a.cam)
    if cap is None:
        print(NO_CAM_MSG)
        return
    thr = parse_class_thr(a.class_thr, names, a.thr)
    print("클래스별 임계값:", thr)
    floor = min(a.conf, 0.05)   # 약한 검출도 일단 받아서 '왜 안 잡히는지' 화면에 보여주기 위함
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if a.mirror:
                frame = cv2.flip(frame, 1)   # 학습 이미지와 같은 좌우 기준이어야 함
            res = pose.predict(frame, verbose=False, imgsz=a.imgsz, conf=floor, device=dev)[0]
            label, dbg = None, []
            if res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None:
                i = int(res.boxes.conf.argmax())
                pconf = float(res.boxes.conf[i])
                kp = res.keypoints.xy[i].cpu().numpy()
                x1, y1, x2, y2 = map(int, res.boxes.xyxy[i].tolist())
                proba = clf.predict_proba([kpts_to_feat(kp)])[0]
                prob = float(proba.max())
                strong = pconf >= a.conf          # 포즈 모델이 손으로 충분히 확신하는가
                if strong:
                    label, prob = decide_label(proba, names, thr)
                color = (0, 255, 0) if strong else (0, 165, 255)   # 주황색 = 손 검출 신뢰도 부족(무시됨)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                for x, y in kp:
                    cv2.circle(frame, (int(x), int(y)), 3, (0, 0, 255), -1)
                cv2.putText(frame, f"{label or 'weak-hand'} {prob:.2f}", (x1, max(y1 - 8, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                dbg = [f"pose conf: {pconf:.2f} (min {a.conf})"] + [f"{n}: {q:.2f} / {thr[n]:.2f}" + (" OK" if q >= thr[n] else "") for n, q in zip(names, proba)]
            else:
                dbg = ["NO HAND (pose model found nothing)"]
            hist.append(label)
            if len(hist) == hist.maxlen and len(set(hist)) == 1 and hist[0] not in (None, "unknown"):
                cv2.putText(frame, f"ACTION: {hist[0]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
            if not a.no_debug:
                for k, t in enumerate(dbg):
                    cv2.putText(frame, t, (10, 60 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
            try:
                cv2.imshow("gesture", frame)
            except cv2.error:
                print(HEADLESS_MSG)
                break
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


# ───────────────────────── CLI ─────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train-pose")
    p.add_argument("--base", default="yolo26n-pose.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32, help="-1이면 GPU 메모리에 맞춰 자동 결정")
    p.add_argument("--device", default="auto", help="auto(GPU 우선) | 0 | cpu")
    p.add_argument("--patience", type=int, default=15, help="조기 종료 기준(에폭)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cache", choices=["none", "ram", "disk"], default="none")
    p.add_argument("--fraction", type=float, default=1.0, help="학습 데이터 사용 비율 0~1")
    p.add_argument("--no-val", action="store_true", help="에폭마다 검증 생략")
    p.add_argument("--no-plots", action="store_true", help="학습 중 그래프/샘플 이미지 저장 생략")
    p.add_argument("--project", default=None, help="결과 저장 폴더 (미지정 시 runs/pose)")
    p.add_argument("--name", default=None, help="실행 이름 (미지정 시 train, train2, ...)")
    p.set_defaults(fn=cmd_train_pose)

    p = sub.add_parser("extract")
    p.add_argument("--root", default="hand4")
    p.add_argument("--pose", required=True)
    p.add_argument("--out", default="hand_feats.npz")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.3, help="GT 박스와 포즈 검출 박스 매칭 최소 IoU")
    p.add_argument("--batch", type=int, default=16, help="추론 배치 크기 (GPU 메모리 부족하면 줄이기)")
    p.add_argument("--device", default="auto", help="auto(GPU 우선) | 0 | cpu")
    p.set_defaults(fn=cmd_extract)

    p = sub.add_parser("train-clf")
    p.add_argument("--npz", default="hand_feats.npz")
    p.add_argument("--out", default="gesture_clf.joblib")
    p.set_defaults(fn=cmd_train_clf)

    p = sub.add_parser("infer")
    p.add_argument("--pose", required=True)
    p.add_argument("--clf", default="gesture_clf.joblib")
    p.add_argument("--cam", default="0", help="웹캠 번호(0,1,...) 또는 영상 파일/스트림 주소")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25, help="손 검출 최소 신뢰도 (낮추면 주먹/가리키기도 잡히기 쉬움)")
    p.add_argument("--thr", type=float, default=0.6, help="DEFAULT_CLASS_THR에 없는 클래스의 임계값")
    p.add_argument("--class-thr", nargs="*", default=None, metavar="CLASS=값",
                   help="클래스별 임계값. 예: --class-thr fist=0.4 left=0.5 right=0.5 palm=0.8")
    p.add_argument("--no-debug", action="store_true", help="화면의 클래스별 확률/신뢰도 표시 끄기")
    p.add_argument("--stable", type=int, default=8, help="같은 결과가 연속 N프레임이어야 ACTION 표시")
    p.add_argument("--mirror", action="store_true", help="셀카처럼 좌우 반전해서 입력")
    p.add_argument("--device", default="auto", help="auto(GPU 우선) | 0 | cpu")
    p.set_defaults(fn=cmd_infer)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()