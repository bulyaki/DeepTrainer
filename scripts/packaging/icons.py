"""Render the layered diamond mark directly at each platform's required size."""
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPolygonF


def write_icon(path: Path, size: int, *, rounded: bool = False) -> None:
    image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 100, size / 100)
    painter.setPen(Qt.PenStyle.NoPen)
    backdrop = QLinearGradient(0, 0, 50, 100)
    backdrop.setColorAt(0, QColor("#203849"))
    backdrop.setColorAt(1, QColor("#101721"))
    painter.setBrush(backdrop)
    if rounded:
        painter.drawRoundedRect(QRectF(5, 5, 90, 90), 20, 20)
    else:
        painter.drawRect(QRectF(0, 0, 100, 100))
    for y, color in ((61, "#489acb"), (48, "#61dbbd")):
        painter.setBrush(QColor(color))
        painter.drawPolygon(QPolygonF([QPointF(x, y + dy) for x, dy in (
            (17, 0), (50, 18), (83, 0), (83, 8), (50, 26), (17, 8))]))
    painter.setBrush(QColor("#95f5dd"))
    painter.drawPolygon(QPolygonF([QPointF(50, 14), QPointF(84, 33),
                                  QPointF(50, 52), QPointF(16, 33)]))
    painter.setBrush(QColor("#18303c"))
    painter.drawPolygon(QPolygonF([QPointF(50, 26), QPointF(63, 33),
                                  QPointF(50, 40), QPointF(37, 33)]))
    painter.end()
    if not image.save(str(path), "PNG"):
        raise OSError(f"Cannot write {path}")
