"""기존 Detector.HandDetector를 대체하는 포즈 기반 검출기.
main.py가 쓰는 인터페이스(detect, check_mapping, Detection)를 그대로 제공합니다.
pose_gesture.py, Detector.py, config.py와 같은 폴더에 두세요.
"""
from pathlib import Path
from typing import Optional

import config
from Detector import Detection            # 기존 Detection을 그대로 사용
from pose_gesture import decide_label, kpts_to_feat, parse_class_thr, pick_device

BASE = Path(__file__).resolve().parent

# config.py에 같은 이름이 있으면 그 값을 쓰고, 없으면 아래 기본값을 씁니다.
POSE_MODEL_PATH = getattr(config, "POSE_MODEL_PATH", str(BASE / "runs/pose/train/weights/best.pt"))
CLF_PATH = getattr(config, "CLF_PATH", str(BASE / "gesture_clf.joblib"))
POSE_CONF = getattr(config, "POSE_CONF", 0.25)       # 손 검출 최소 신뢰도
CLASS_THR_DEFAULT = getattr(config, "CLASS_THR", 0.7)  # 분류기 확률 임계값


class PoseHandDetector:
    def __init__(self):
        import joblib
        from ultralytics import YOLO

        for label, p in (("포즈 모델", POSE_MODEL_PATH), ("분류기", CLF_PATH)):
            if not Path(p).is_file():
                raise FileNotFoundError(f"{label} 파일을 찾을 수 없습니다: {p}")

        pack = joblib.load(CLF_PATH)
        self.clf, self.names = pack["clf"], pack["names"]
        self.thr = parse_class_thr(None, self.names, CLASS_THR_DEFAULT)
        self.device = pick_device("auto")
        self.pose = YOLO(POSE_MODEL_PATH)
        print(f"[POSE] 포즈 모델: {POSE_MODEL_PATH}")
        print(f"[POSE] 분류기: {CLF_PATH}")

    def check_mapping(self):
        """분류기 클래스 이름과 config.GESTURE_ACTIONS가 맞는지 시작할 때 점검."""
        names = list(self.names.values()) if isinstance(self.names, dict) else list(self.names)
        print("[POSE] 클래스:", names)
        for n in names:
            if n not in config.GESTURE_ACTIONS:
                print(f"[WARN] '{n}' 은(는) GESTURE_ACTIONS에 없음 -> 이 제스처는 동작 안 함")
        for k in config.GESTURE_ACTIONS:
            if k not in names:
                print(f"[WARN] GESTURE_ACTIONS의 '{k}' 은(는) 분류기에 없는 라벨")

    def detect(self, frame) -> Optional[Detection]:
        """프레임에서 가장 신뢰도 높은 손 1개를 반환. 없으면 None."""
        res = self.pose.predict(frame, conf=POSE_CONF, imgsz=config.IMGSZ,
                                device=self.device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
            return None
        i = int(res.boxes.conf.argmax())
        kp = res.keypoints.xy[i].cpu().numpy()
        proba = self.clf.predict_proba([kpts_to_feat(kp)])[0]
        label, prob = decide_label(proba, self.names, self.thr)
        x1, y1, x2, y2 = res.boxes.xyxy[i].tolist()
        return Detection(
            label=label,
            conf=float(prob),
            cx=(x1 + x2) / 2,
            cy=(y1 + y2) / 2,
            bbox=(x1, y1, x2, y2),
        )
