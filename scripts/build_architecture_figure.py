"""Render the editable chapter 2 architecture SVG to a print-quality PNG.

Run with calibre-debug -e scripts/build_architecture_figure.py.
"""

from pathlib import Path

from qt.core import QApplication, QFontDatabase, QImage, QPainter, QSvgRenderer


def main():
    app = QApplication([])
    QFontDatabase.addApplicationFont("C:/Windows/Fonts/times.ttf")
    output = Path(__file__).resolve().parents[1] / "docs/report/figures"
    renderer = QSvgRenderer(str(output / "simulator_architecture.svg"))
    if not renderer.isValid():
        raise RuntimeError("Invalid architecture SVG")
    size = renderer.defaultSize()
    picture = QImage(size.width() * 3, size.height() * 3,
                     QImage.Format.Format_ARGB32)
    picture.fill(0xffffffff)
    painter = QPainter(picture)
    renderer.render(painter)
    painter.end()
    if not picture.save(str(output / "simulator_architecture.png")):
        raise RuntimeError("PNG export failed")
    print(f"Saved simulator_architecture.png: {picture.width()} x {picture.height()}")


if __name__ == "__main__":
    main()
