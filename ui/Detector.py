"""YOLO 파트와의 접점. UI 쪽은 이 파일의 Detection만 사용한다.
- 일반 탐지 모델: 모델이 주는 클래스 이름이 곧 제스처 라벨
- 키포인트(pose) 모델: 손 21점으로 palm / fist / left / right 를 직접 판별"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
from ultralytics import YOLO

import config
from gesture_rules import classify


@dataclass
class Detection:
    label: str
    conf: float
    cx: float          # 바운딩 박스 중심 (프레임 픽셀 좌표)
    cy: float
    bbox: tuple        # (x1, y1, x2, y2)
    info: str = ""     # 손가락 펴짐 (엄지,검지,중지,약지,새끼 = 1/0) - 튜닝용
    keypoints: object = None


def _to_np(x):
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


class HandDetector:
    def __init__(self, model_path: str = config.MODEL_PATH):
        self.model = YOLO(model_path)
        self.is_pose = getattr(self.model, "task", "") == "pose"
        self.use_kpt = self.is_pose and config.USE_KEYPOINT_GESTURES
        self._warned_kpt = False

    def check_mapping(self):
        """모델 정보 출력 + config.GESTURE_ACTIONS가 맞는지 시작할 때 점검."""
        names = list(self.model.names.values())
        try:
            kpt_shape = getattr(self.model.model, "yaml", {}).get("kpt_shape")
        except Exception:
            kpt_shape = None
        print(f"[MODEL] 클래스: {names} | task: {getattr(self.model, 'task', '?')} | 키포인트: {kpt_shape}")

        if self.use_kpt:
            valid = {"palm", "fist", "left", "right"}
            print("[MODEL] 키포인트 모드: 손 모양(palm/fist/left/right)을 관절 점으로 판별합니다.")
            if kpt_shape and kpt_shape[0] != 21:
                print(f"[WARN] 키포인트가 {kpt_shape[0]}개입니다. 21개(표준 손)가 아니면 판별이 틀립니다.")
            for k in config.GESTURE_ACTIONS:
                if k not in valid:
                    print(f"[WARN] GESTURE_ACTIONS의 '{k}' 은(는) 키포인트 모드에서 만들 수 없는 라벨")
            return

        for n in names:
            if n not in config.GESTURE_ACTIONS:
                print(f"[WARN] '{n}' 은(는) GESTURE_ACTIONS에 없음 -> 이 제스처는 동작 안 함")
        for k in config.GESTURE_ACTIONS:
            if k not in names:
                print(f"[WARN] GESTURE_ACTIONS의 '{k}' 은(는) 모델에 없는 라벨")

    def detect(self, frame) -> Optional[Detection]:
        """프레임에서 가장 신뢰도 높은 손 1개를 반환. 없으면 None."""
        res = self.model.predict(
            frame, conf=config.CONF_THRESHOLD, imgsz=config.IMGSZ, verbose=False
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return None
        i = int(res.boxes.conf.argmax())
        x1, y1, x2, y2 = res.boxes.xyxy[i].tolist()
        label = res.names[int(res.boxes.cls[i])]
        info, kpts = "", None

        if self.use_kpt and res.keypoints is not None and len(res.keypoints.xy) > i:
            k = _to_np(res.keypoints.xy[i])
            if k.shape[0] >= 21:
                gesture, states = classify(k, config.MIRROR)
                label = gesture or "hand"                 # 모양이 애매하면 'hand' (동작 없음)
                info = "".join("1" if s else "0" for s in states)
                kpts = k
            elif not self._warned_kpt:
                self._warned_kpt = True
                print(f"[WARN] 키포인트가 {k.shape[0]}개라 손 모양을 판별할 수 없습니다.")

        return Detection(
            label=label,
            conf=float(res.boxes.conf[i]),
            cx=(x1 + x2) / 2,
            cy=(y1 + y2) / 2,
            bbox=(x1, y1, x2, y2),
            info=info,
            keypoints=kpts,
        )