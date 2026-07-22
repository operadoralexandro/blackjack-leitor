"""Visão computacional calibrável para vídeos de cartas.

O reconhecimento usa modelos visuais salvos pelo próprio usuário. Isso evita
um modelo pesado e permite adaptar o leitor à fonte e ao desenho das cartas do
vídeo que estiver sendo estudado.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np


VALID_RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
HI_LO = {
    "A": -1, "2": 1, "3": 1, "4": 1, "5": 1, "6": 1,
    "7": 0, "8": 0, "9": 0, "10": -1, "J": -1, "Q": -1, "K": -1,
}


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    card_image: np.ndarray
    glyph: np.ndarray
    label: str = "?"
    confidence: float = 0.0

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return x + (w / 2), y + (h / 2)


def _order_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype="float32")
    ordered = np.zeros((4, 2), dtype="float32")
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)
    ordered[0] = points[np.argmin(sums)]       # superior esquerdo
    ordered[2] = points[np.argmax(sums)]       # inferior direito
    ordered[1] = points[np.argmin(diffs)]      # superior direito
    ordered[3] = points[np.argmax(diffs)]      # inferior esquerdo
    return ordered


def _warp_card(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
    src = _order_points(box)
    width_a = np.linalg.norm(src[2] - src[3])
    width_b = np.linalg.norm(src[1] - src[0])
    height_a = np.linalg.norm(src[1] - src[2])
    height_b = np.linalg.norm(src[0] - src[3])
    width = max(int(width_a), int(width_b), 1)
    height = max(int(height_a), int(height_b), 1)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(frame, matrix, (width, height))
    if warped.shape[1] > warped.shape[0]:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(warped, (110, 160), interpolation=cv2.INTER_AREA)


def extract_glyph(card_image: np.ndarray) -> np.ndarray:
    """Extrai e normaliza o símbolo do valor no canto superior esquerdo."""
    gray = cv2.cvtColor(card_image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    crop = gray[3:max(12, int(h * 0.31)), 3:max(12, int(w * 0.48))]
    crop = cv2.GaussianBlur(crop, (3, 3), 0)
    _, binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    keep = np.zeros_like(binary)
    components: list[tuple[int, int, int, int, int]] = []
    for index in range(1, count):
        x, y, cw, ch, area = stats[index]
        if area >= 5 and ch >= 4 and cw < crop.shape[1] * 0.9:
            components.append((x, y, cw, ch, area))
    if components:
        top_y = min(item[1] for item in components)
        for index in range(1, count):
            x, y, cw, ch, area = stats[index]
            # O 10 possui dois componentes; mantém glifos alinhados no topo.
            if area >= 5 and y <= top_y + max(9, int(crop.shape[0] * 0.25)):
                keep[labels == index] = 255
    else:
        keep = binary

    coords = cv2.findNonZero(keep)
    if coords is None:
        return cv2.resize(binary, (40, 52), interpolation=cv2.INTER_AREA)
    x, y, cw, ch = cv2.boundingRect(coords)
    glyph = keep[y:y + ch, x:x + cw]
    canvas = np.zeros((60, 46), dtype=np.uint8)
    scale = min(40 / max(cw, 1), 54 / max(ch, 1))
    resized = cv2.resize(glyph, (max(1, int(cw * scale)), max(1, int(ch * scale))), interpolation=cv2.INTER_NEAREST)
    oy = (canvas.shape[0] - resized.shape[0]) // 2
    ox = (canvas.shape[1] - resized.shape[1]) // 2
    canvas[oy:oy + resized.shape[0], ox:ox + resized.shape[1]] = resized
    return canvas


def _normalize_mask(mask: np.ndarray) -> np.ndarray:
    coords = cv2.findNonZero(mask)
    if coords is None:
        return np.zeros((60, 46), dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(coords)
    glyph = mask[y:y + h, x:x + w]
    canvas = np.zeros((60, 46), dtype=np.uint8)
    scale = min(40 / max(w, 1), 54 / max(h, 1))
    resized = cv2.resize(
        glyph,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_NEAREST,
    )
    oy = (canvas.shape[0] - resized.shape[0]) // 2
    ox = (canvas.shape[1] - resized.shape[1]) // 2
    canvas[oy:oy + resized.shape[0], ox:ox + resized.shape[1]] = resized
    return canvas


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def _inside_live_card_area(cx: float, cy: float, width: int, height: int) -> bool:
    nx, ny = cx / max(width, 1), cy / max(height, 1)
    anchors = ((.500,.105),(.705,.375),(.615,.555),(.505,.645),
               (.405,.650),(.330,.565),(.270,.455),(.205,.335))
    return any(abs(nx-ax) < .075 and abs(ny-ay) < .095 for ax, ay in anchors)


def detect_cards(frame: np.ndarray) -> list[Detection]:
    """Localiza marcas escuras/coloridas sobre o fundo claro das cartas.

    Em transmissões, as cartas frequentemente ficam sobrepostas e o retângulo
    completo desaparece. Detectar diretamente as marcas do valor é mais estável
    do que exigir o contorno inteiro de cada carta.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    mask = np.where(blackhat > 25, 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    components: list[tuple[int, int, int, int, float]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if 3 <= w <= 30 and 5 <= h <= 28 and 5 <= area <= 320:
            components.append((x, y, w, h, area))

    # No caso de "10", calibrar o glifo 0 como valor 10 é intencional. Como não
    # há carta de valor zero, isso reduz bastante os falsos candidatos.
    boxes: list[tuple[int, int, int, int]] = [(x, y, w, h) for x, y, w, h, _ in components]

    detections: list[Detection] = []
    for x, y, w, h in boxes:
        if not _inside_live_card_area(x+w/2, y+h/2, frame.shape[1], frame.shape[0]):
            continue
        pad = max(3, int(max(w, h) * 0.28))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(frame.shape[1], x + w + pad), min(frame.shape[0], y + h + pad)
        local_gray = gray[y0:y1, x0:x1]
        if local_gray.size == 0 or local_gray.mean() < 185:
            continue
        # O canto de uma carta é predominantemente claro e pouco saturado.
        # Isto elimina letras bege da mesa e grande parte das fichas vermelhas.
        local_bgr = frame[y0:y1, x0:x1]
        local_hsv = cv2.cvtColor(local_bgr, cv2.COLOR_BGR2HSV)
        bright_neutral = (local_hsv[:, :, 2] > 175) & (local_hsv[:, :, 1] < 105)
        if float(np.mean(bright_neutral)) < .55:
            continue
        local_mask = mask[y0:y1, x0:x1]
        glyph = _normalize_mask(local_mask)
        if cv2.countNonZero(glyph) < 16:
            continue
        candidate = Detection(
            bbox=(x0, y0, x1 - x0, y1 - y0),
            card_image=frame[y0:y1, x0:x1].copy(),
            glyph=glyph,
        )
        if any(_iou(candidate.bbox, old.bbox) > 0.72 for old in detections):
            continue
        detections.append(candidate)

    detections.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
    return detections


class TemplateStore:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.templates: dict[str, list[np.ndarray]] = {}
        self.reload()

    def reload(self) -> None:
        self.templates = {rank: [] for rank in VALID_RANKS}
        for rank in VALID_RANKS:
            for path in sorted(self.directory.glob(f"{rank}_*.png")):
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if image is not None:
                    self.templates[rank].append(cv2.resize(image, (46, 60)))

    @property
    def sample_count(self) -> int:
        return sum(map(len, self.templates.values()))

    @property
    def covered_ranks(self) -> int:
        return sum(bool(items) for items in self.templates.values())

    def save(self, rank: str, glyph: np.ndarray) -> Path:
        if rank not in VALID_RANKS:
            raise ValueError("Valor de carta inválido.")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        suffix = len(self.templates.get(rank, [])) + 1
        path = self.directory / f"{rank}_{stamp}_{suffix:02d}.png"
        cv2.imwrite(str(path), glyph)
        self.reload()
        return path

    def classify(self, glyph: np.ndarray, minimum_confidence: float = 0.58) -> tuple[str, float]:
        if not self.sample_count:
            return "?", 0.0
        glyph = cv2.resize(glyph, (46, 60), interpolation=cv2.INTER_NEAREST)
        best_label, best_score = "?", -1.0
        variants = [glyph, cv2.rotate(glyph, cv2.ROTATE_180)]
        for label, samples in self.templates.items():
            for sample in samples:
                for variant in variants:
                    score = float(cv2.matchTemplate(variant, sample, cv2.TM_CCOEFF_NORMED)[0, 0])
                    if score > best_score:
                        best_label, best_score = label, score
        if best_score < minimum_confidence:
            return "?", max(best_score, 0.0)
        return best_label, best_score

    def classify_all(
        self,
        detections: list[Detection],
        minimum_confidence: float = 0.58,
    ) -> list[Detection]:
        for detection in detections:
            detection.label, detection.confidence = self.classify(
                detection.glyph,
                minimum_confidence=minimum_confidence,
            )
        return detections


class StableTracker:
    """Confirma cartas ao longo do vídeo sem repetir ou fundir cartas iguais."""

    def __init__(self, stable_frames: int = 3, expiration_frames: int = 12):
        self.stable_frames = stable_frames
        self.expiration_frames = expiration_frames
        self.tracks: list[dict] = []

    def reset(self) -> None:
        self.tracks.clear()

    def update(self, detections: list[Detection]) -> list[str]:
        for track in self.tracks:
            track["miss"] += 1
        newly_confirmed: list[str] = []
        matched_track_ids: set[int] = set()

        for detection in detections:
            if detection.label == "?":
                continue
            cx, cy = detection.center
            candidates = [
                (index, track) for index, track in enumerate(self.tracks)
                if index not in matched_track_ids
                if track["label"] == detection.label
                and ((track["x"] - cx) ** 2 + (track["y"] - cy) ** 2) ** 0.5 < 55
            ]
            if candidates:
                track_index, track = min(
                    candidates,
                    key=lambda item: (item[1]["x"] - cx) ** 2 + (item[1]["y"] - cy) ** 2,
                )
                matched_track_ids.add(track_index)
                track.update(x=cx, y=cy, miss=0, streak=track["streak"] + 1)
            else:
                track = {"label": detection.label, "x": cx, "y": cy, "miss": 0, "streak": 1, "counted": False}
                self.tracks.append(track)
                matched_track_ids.add(len(self.tracks) - 1)
            if track["streak"] >= self.stable_frames and not track["counted"]:
                track["counted"] = True
                newly_confirmed.append(track["label"])

        self.tracks = [track for track in self.tracks if track["miss"] <= self.expiration_frames]
        return newly_confirmed


def annotate_frame(frame: np.ndarray, detections: list[Detection], selected_index: int | None = None) -> np.ndarray:
    output = frame.copy()
    for index, detection in enumerate(detections):
        x, y, w, h = detection.bbox
        if index == selected_index:
            color, thickness = (255, 80, 230), 3
        else:
            color = (72, 213, 130) if detection.label != "?" else (72, 163, 255)
            thickness = 1
        cv2.rectangle(output, (x, y), (x + w, y + h), color, thickness)
        text = f"#{index + 1} {detection.label}"
        if detection.label != "?":
            text += f" {detection.confidence:.0%}"
        cv2.putText(output, text, (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return output
