"""설정 모음. 팀원이 코드 건드리지 않고 여기만 수정하면 되도록 분리."""
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = "runs/runs/pose/train/weights/best.pt"


def resolve_model_path(default_path: str = DEFAULT_MODEL_PATH) -> str:
    """모델(best.pt) 경로 자동 탐색. 팀원마다 경로가 달라도 이 파일을 안 고쳐도 됨."""
    # 1순위: train.py가 학습 직후 남긴 latest_model.txt
    for base in (BASE_DIR, Path.cwd()):
        f = base / "latest_model.txt"
        try:
            if f.is_file():
                p = f.read_text(encoding="utf-8").strip().strip('"')
                if p.lower().endswith(".pt") and Path(p).is_file():
                    return p
        except Exception:
            pass

    # 2순위: 클립보드에 실제 존재하는 .pt 파일 경로가 들어있는 경우
    try:
        clip = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "Get-Clipboard"],
            text=True, timeout=3,
        ).strip().strip('"')
        if clip.lower().endswith(".pt") and Path(clip).is_file():
            return clip
    except Exception:
        pass

    # 3순위: runs 아래 가장 최근에 만들어진 best.pt
    candidates = []
    for base in (BASE_DIR, Path.cwd()):
        candidates += list((base / "runs").glob("**/weights/best.pt"))
    if candidates:
        return str(max(candidates, key=lambda p: p.stat().st_mtime))

    # 4순위: 기본 경로 (config.py가 있는 폴더 기준)
    return str(BASE_DIR / default_path)


# ---------- 모델 / 카메라 ----------
MODEL_PATH = resolve_model_path()
print(f"[CONFIG] 사용할 모델: {MODEL_PATH}")
CAMERA_INDEX = 0
FRAME_W, FRAME_H = 640, 480
CONF_THRESHOLD = 0.5
IMGSZ = 640
MIRROR = True
SHOW_PREVIEW = True
PREVIEW_W, PREVIEW_H = 400, 300

# ---------- 포즈 모델 / 분류기 ----------
POSE_MODEL_PATH = r"C:\Users\user\Documents\Final_Project\pose-estimation\runs\pose\train\weights\best.pt"
CLF_PATH = r"C:\Users\user\Documents\Final_Project\pose-estimation\gesture_clf.joblib"
POSE_CONF = 0.25
CLASS_THR = 0.7

# ---------- 좌표 변환 ----------
ROI_MARGIN = 0.15
SMOOTHING_ALPHA = 0.35

# ---------- 제스처 안정화 ----------
CONFIRM_FRAMES = 5
COOLDOWN_SEC = 0.8

# ---------- 제스처 라벨 -> 동작 매핑 ----------
GESTURE_ACTIONS = {
    "right": "next",      # 검지로 오른쪽 가리키기 -> 다음 슬라이드
    "left": "prev",       # 검지로 왼쪽 가리키기 -> 이전 슬라이드
    "palm": "start",      # 손가락 5개 펴기 -> 슬라이드쇼 시작 (F5)
    "fist": "end",        # 주먹 -> 슬라이드쇼 종료 (Esc)
}

# ---------- 키포인트 기반 제스처 판별 (pose 모델용) ----------
USE_KEYPOINT_GESTURES = True   # pose 모델이면 관절 점으로 palm/fist/left/right 판별
FINGER_EXT_RATIO = 1.15        # 손끝이 PIP보다 손목에서 이 배수 이상 멀면 '펴짐' (손가락 판정이 흔들리면 조절)
THUMB_EXT_RATIO = 0.6          # 엄지 끝~검지 뿌리 거리 / 손바닥 크기 가 이보다 크면 '펴짐'
PALM_REQUIRE_THUMB = False     # True: 엄지까지 펴야 palm (5개), False: 4개만 펴도 palm
POINT_HORIZONTAL_RATIO = 1.0   # 검지가 가로(좌/우)로 향해야 하는 정도 (클수록 더 수평이어야 함)

# ---------- 화면에 잠깐 뜨는 안내 문구 ----------
ACTION_LABELS = {
    "next": "다음 슬라이드 ▶", "prev": "◀ 이전 슬라이드",
    "start": "슬라이드쇼 시작", "end": "슬라이드쇼 종료",
    "clear": "판서 지우기", "pointer": "레이저 포인터", "draw": "판서 모드",
}
TOAST_MS = 1400

# ---------- 동작별 색상 ----------
ACTION_COLORS = {
    "next": "#16a34a", "prev": "#0891b2",
    "start": "#7c3aed", "end": "#dc2626",
    "clear": "#6b7280", "pointer": "#dc2626", "draw": "#f59e0b",
}
IDLE_COLOR = "#6b7280"

# ---------- 작은 동작 표시 창 (panel.py) ----------
PANEL_W, PANEL_H = 400, 150
PANEL_COMPACT_W, PANEL_COMPACT_H = 240, 64
PANEL_IDLE_ALPHA = 0.6
PANEL_ACTIVE_ALPHA = 1.0
PANEL_ANIM_MS = 100
PANEL_FLASH_MS = 1500
SHOW_TOAST = False

# ---------- PPT 연동 ----------
FORCE_FOCUS_PRESENTATION = True
PRESENTATION_WINDOW_KEYWORDS = ["슬라이드 쇼", "Slide Show", "PowerPoint"]

CONTINUOUS_ACTIONS = {"pointer", "draw"}
DISCRETE_ACTIONS = {"next", "prev", "start", "end", "clear"}

# ---------- 오버레이 스타일 ----------
POINTER_COLOR = "red"
POINTER_RADIUS = 16
PEN_COLOR = "#ff3b30"
PEN_WIDTH = 7

# ---------- 카메라 ON/OFF 표시 (동작 창 오른쪽 위 배지) ----------
SHOW_CAMERA_STATUS = True

CAMERA_STATUS_LABELS = {
    "connected": "ON",
    "disconnected": "OFF",
}

CAMERA_STATUS_COLORS = {
    "connected": "#16a34a",
    "disconnected": "#dc2626",
}

CAMERA_RETRY_SEC = 3          # 카메라가 꺼진 상태에서 재연결을 시도하는 간격(초)
CAMERA_FAIL_LIMIT = 30        # 프레임을 이만큼 연속으로 못 읽으면 '연결 끊김'으로 판단