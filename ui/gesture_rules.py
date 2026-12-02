"""손 키포인트(21개)로 제스처를 판별하는 규칙. 모델 없이도 테스트 가능한 순수 함수.

키포인트 순서 (표준 손 21점):
  0 손목 / 1~4 엄지(CMC,MCP,IP,TIP) / 5~8 검지 / 9~12 중지 / 13~16 약지 / 17~20 새끼
  각 손가락은 (MCP, PIP, DIP, TIP) 순서.

판별 규칙
  - 손가락이 '펴짐'  : 손목~손끝 거리 > 손목~PIP 거리 x FINGER_EXT_RATIO  (회전/크기에 무관)
  - 엄지가 '펴짐'    : 엄지 끝~검지 MCP 거리 > 손바닥 크기 x THUMB_EXT_RATIO
  - palm  : 검지~새끼 4개가 모두 펴짐
  - fist  : 검지~새끼 4개가 모두 접힘
  - right / left : 검지만 펴고 가로 방향으로 가리킴
"""
import numpy as np

import config

# (MCP, PIP, TIP) 인덱스
FINGERS = {"index": (5, 6, 8), "middle": (9, 10, 12), "ring": (13, 14, 16), "pinky": (17, 18, 20)}


def _d(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def finger_states(k):
    """(엄지, 검지, 중지, 약지, 새끼) 펴짐 여부 5개."""
    wrist = k[0]
    palm = max(_d(k[0], k[9]), 1e-6)                       # 손바닥 크기 기준 (손목~중지 MCP)
    thumb = _d(k[4], k[5]) / palm > config.THUMB_EXT_RATIO
    states = [thumb]
    for name in ("index", "middle", "ring", "pinky"):
        _, pip, tip = FINGERS[name]
        states.append(_d(k[tip], wrist) > _d(k[pip], wrist) * config.FINGER_EXT_RATIO)
    return tuple(bool(s) for s in states)


def classify(k, mirrored: bool = True):
    """키포인트 (21,2) -> (라벨 or None, 펴짐 상태 5개).
    mirrored=True: 좌우 반전된(거울) 프레임 기준. 화면 오른쪽을 가리키면 사용자 오른쪽."""
    states = finger_states(k)
    thumb, index, middle, ring, pinky = states
    n = int(index) + int(middle) + int(ring) + int(pinky)

    if n == 4 and (thumb or not config.PALM_REQUIRE_THUMB):
        return "palm", states
    if n == 0:
        return "fist", states
    if n == 1 and index:                                    # 검지만 펴기 -> 가로 방향이면 좌/우
        dx, dy = k[8][0] - k[5][0], k[8][1] - k[5][1]
        if abs(dx) >= abs(dy) * config.POINT_HORIZONTAL_RATIO:
            right = dx > 0
            if not mirrored:
                right = not right
            return ("right" if right else "left"), states
    return None, states