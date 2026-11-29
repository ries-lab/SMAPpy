"""A movie in a result's figure tab (`Plot.movie`): played at its own pixels,
with a slider, the frame rate and *Save movie...*.

A plugin that makes a movie of the raw frames -- *Tracking summary*'s boxed
walkers -- cannot use the Render tab's player, which narrows localization
layers and draws them again; here the frames are the movie's own, drawn by
it (``movie.frame(k)``, 8-bit RGB) when shown, scaled to the pane without
smoothing, so what is seen is what is written: no video codec between the
movie and the eye.

The timer is a `QTimer`'s ``timeout``, never a ``singleShot`` (one that
raises leaves PySide in a state the next override segfaults in), and a
tick that raises stops the playing and says so.
"""
from __future__ import annotations

import traceback

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

MOVIE_FILTER = "MP4 (*.mp4);;TIFF stack, lossless (*.tif);;GIF (*.gif)"


def as_qimage(rgb: np.ndarray) -> QImage:
    """An (h, w, 3) uint8 array as a QImage that owns a copy of it."""
    rgb = np.ascontiguousarray(rgb, np.uint8)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class MoviePicture(QLabel):
    """The frame, as large as the pane allows at a whole or a fractional
    scale, never smoothed: a camera pixel stays a square."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(120, 120)
        self.setStyleSheet("background: black;")
        self.image = None

    def show_image(self, image: QImage) -> None:
        self.image = image
        self._fit()

    def _fit(self) -> None:
        if self.image is None:
            return
        self.setPixmap(QPixmap.fromImage(self.image).scaled(
            self.size(), Qt.KeepAspectRatio, Qt.FastTransformation))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()


class MoviePlayer(QWidget):
    """Play, a slider, the time, the frame rate and *Save movie...*."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.movie = None
        self.index = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.picture = MoviePicture(self)
        layout.addWidget(self.picture, 1)
        row = QHBoxLayout()
        self.play = QPushButton("Play")
        self.play.setCheckable(True)
        self.play.setToolTip("play the movie, from where the slider is; again to pause")
        self.play.toggled.connect(self._guarded_play)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setToolTip("the frame shown")
        self.slider.valueChanged.connect(self._on_slider)
        self.time = QLabel("")
        self.time.setMinimumWidth(70)
        self.rate = QDoubleSpinBox()
        self.rate.setRange(0.5, 100.0)
        self.rate.setDecimals(1)
        self.rate.setSuffix(" fps")
        self.rate.setToolTip("frames per second, playing here and in a saved movie")
        self.rate.valueChanged.connect(self._set_rate)
        self.save = QPushButton("Save movie...")
        self.save.setToolTip("write the movie: MP4, a lossless TIFF stack or a GIF, by the "
                             "extension")
        self.save.clicked.connect(self.save_movie)
        for w in (self.play, self.slider, self.time, self.rate, self.save):
            row.addWidget(w, 1 if w is self.slider else 0)
        layout.addLayout(row)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

    def set_movie(self, movie) -> None:
        """Show ``movie`` from its first frame, at its frame rate."""
        self.timer.stop()
        self.play.setChecked(False)
        self.movie = movie
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(movie.n - 1, 0))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.rate.blockSignals(True)
        self.rate.setValue(float(getattr(movie, "fps", 10.0) or 10.0))
        self.rate.blockSignals(False)
        self.show_frame(0)

    def show_frame(self, k: int) -> None:
        if self.movie is None or not self.movie.n:
            return
        self.index = int(k) % self.movie.n
        self.picture.show_image(as_qimage(self.movie.frame(self.index)))
        label = getattr(self.movie, "label", None)
        self.time.setText(label(self.index) if label else f"{self.index + 1}/{self.movie.n}")

    def _on_slider(self, k: int) -> None:
        self.show_frame(k)

    def _set_rate(self, fps: float) -> None:
        if self.movie is not None:
            self.movie.fps = float(fps)
        self.timer.setInterval(max(round(1000.0 / max(fps, 0.1)), 5))

    def _guarded_play(self, on: bool) -> None:
        if on and self.movie is not None:
            self._set_rate(self.rate.value())
            self.timer.start()
            self.play.setText("Pause")
        else:
            self.timer.stop()
            self.play.setText("Play")

    def _tick(self) -> None:
        try:
            k = (self.index + 1) % self.movie.n
            self.slider.setValue(k)          # draws the frame (`_on_slider`)
        except Exception:                    # noqa: BLE001 -- a tick never raises into Qt
            traceback.print_exc()
            self.play.setChecked(False)
            self.time.setText("stopped: see the console")

    def stop(self) -> None:
        self.timer.stop()
        self.play.setChecked(False)

    def save_movie(self, path: str = "") -> None:
        """Ask where (unless ``path``), then write the movie there."""
        if self.movie is None:
            return
        self.stop()
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save movie", "", MOVIE_FILTER)
        if not path:
            return
        from PySide6.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.movie.write(path, fps=self.rate.value())
        except Exception as error:           # noqa: BLE001 -- said in a dialog
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Save movie", f"{type(error).__name__}: {error}")
            return
        QApplication.restoreOverrideCursor()
        self.time.setText("saved")

    def clipboard_image(self):
        return self.picture.image
