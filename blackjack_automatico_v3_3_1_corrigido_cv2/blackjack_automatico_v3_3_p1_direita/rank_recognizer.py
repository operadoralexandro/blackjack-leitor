"""Reconhecedor interno de valores de carta, sem calibração pelo usuário."""
from __future__ import annotations

import cv2
import numpy as np

RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
FONTS = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
         cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX)


def _normalize(mask: np.ndarray) -> np.ndarray:
    mask = (mask > 0).astype(np.uint8) * 255
    points = cv2.findNonZero(mask)
    if points is None:
        return np.zeros((64, 48), np.uint8)
    x, y, w, h = cv2.boundingRect(points)
    glyph = mask[y:y+h, x:x+w]
    canvas = np.zeros((64, 48), np.uint8)
    scale = min(42 / max(w, 1), 58 / max(h, 1))
    glyph = cv2.resize(glyph, (max(1, round(w*scale)), max(1, round(h*scale))),
                       interpolation=cv2.INTER_NEAREST)
    oy, ox = (64-glyph.shape[0])//2, (48-glyph.shape[1])//2
    canvas[oy:oy+glyph.shape[0], ox:ox+glyph.shape[1]] = glyph
    return canvas


def _feature(mask: np.ndarray) -> np.ndarray:
    """Extrai HOG sem depender de ``cv2.HOGDescriptor``.

    Algumas distribuicoes do OpenCV para Python/Windows nao incluem essa
    classe. Esta implementacao NumPy mantem o reconhecedor portavel.
    """
    image = _normalize(mask).astype(np.float32) / 255.0
    gy, gx = np.gradient(image)
    magnitude = np.hypot(gx, gy)
    angle = (np.degrees(np.arctan2(gy, gx)) % 180.0)

    cell_size, bins = 8, 9
    bin_width = 180.0 / bins
    cells_y, cells_x = image.shape[0] // cell_size, image.shape[1] // cell_size
    hist = np.zeros((cells_y, cells_x, bins), dtype=np.float32)
    for cy in range(cells_y):
        for cx in range(cells_x):
            ys = slice(cy * cell_size, (cy + 1) * cell_size)
            xs = slice(cx * cell_size, (cx + 1) * cell_size)
            cell_bins = np.floor(angle[ys, xs] / bin_width).astype(np.int32) % bins
            cell_mags = magnitude[ys, xs]
            hist[cy, cx] = np.bincount(
                cell_bins.ravel(), weights=cell_mags.ravel(), minlength=bins
            )[:bins]

    blocks = []
    for cy in range(cells_y - 1):
        for cx in range(cells_x - 1):
            block = hist[cy:cy + 2, cx:cx + 2].ravel()
            block /= np.sqrt(np.dot(block, block) + 1e-6)
            blocks.append(block)
    return np.concatenate(blocks).astype(np.float32)


class BuiltinRankRecognizer:
    """KNN treinado na abertura com variações tipográficas já embutidas."""
    def __init__(self):
        samples, labels = [], []
        for index, rank in enumerate(RANKS):
            for font in FONTS:
                for scale in (.72, .84, .96, 1.08, 1.20):
                    for thickness in (1, 2, 3):
                        image = np.zeros((96, 76), np.uint8)
                        size, _ = cv2.getTextSize(rank, font, scale, thickness)
                        x = max(1, (76-size[0])//2)
                        y = max(size[1]+2, (96+size[1])//2)
                        cv2.putText(image, rank, (x, y), font, scale, 255,
                                    thickness, cv2.LINE_AA)
                        _, image = cv2.threshold(image, 70, 255, cv2.THRESH_BINARY)
                        samples.append(_feature(image)); labels.append(index)
        self.samples = np.asarray(samples, np.float32)
        self.labels = np.asarray(labels, np.int32)
        self.knn = cv2.ml.KNearest_create()
        self.knn.train(self.samples, cv2.ml.ROW_SAMPLE, self.labels)

    def classify(self, glyph: np.ndarray) -> tuple[str, float]:
        query = _feature(glyph).reshape(1, -1)
        _, result, neighbours, distances = self.knn.findNearest(query, k=7)
        votes: dict[int, float] = {}
        for label, distance in zip(neighbours[0], distances[0]):
            key = int(label); votes[key] = votes.get(key, 0.0) + 1.0/(1.0+float(distance))
        ordered = sorted(votes.items(), key=lambda item:item[1], reverse=True)
        best, best_score = ordered[0]
        second = ordered[1][1] if len(ordered)>1 else 0.0
        vote_ratio = best_score / max(sum(votes.values()), 1e-9)
        margin = (best_score-second)/max(best_score, 1e-9)
        confidence = min(.89, .55*vote_ratio + .45*margin)
        # Um resultado só é aceito após boa concordância entre vizinhos. O
        # rastreador ao vivo ainda exige repetição em quadros consecutivos.
        return (RANKS[best], confidence) if confidence >= .58 else ("?", confidence)

    def classify_all(self, detections):
        for detection in detections:
            detection.label, detection.confidence = self.classify(detection.glyph)
        return detections
