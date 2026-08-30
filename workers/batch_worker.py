"""
workers.batch_worker
=====================
Runs `core.pipeline.analyze_image` for a list of files on a background
QThread so the GUI never freezes. Emits progress/result/error signals per
file plus a finished signal at the end.

Single-shot analysis in the GUI (gui/main_window.py) and batch analysis
here both call into `core.pipeline` -- there is exactly one implementation
of the scientific pipeline (spec item 18).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6 import QtCore

from core.models import AnalysisParameters, AnalysisResult, default_parameters
from core.pipeline import AnalysisError, analyze_image


class BatchWorker(QtCore.QObject):
    """Lives on a QThread. Controlled via `start()`/`cancel()`."""

    fileStarted = QtCore.Signal(int, str)                 # index, filename
    fileFinished = QtCore.Signal(int, str, object)         # index, filename, AnalysisResult
    fileFailed = QtCore.Signal(int, str, str)              # index, filename, error message
    progress = QtCore.Signal(int, int)                     # completed, total
    finished = QtCore.Signal(int, int)                     # n_success, n_failed

    def __init__(self, files: List[Path], params: AnalysisParameters, parent=None):
        super().__init__(parent)
        self.files = list(files)
        self.params = params
        self._cancelled = False
        self.results: List[AnalysisResult] = []

    @QtCore.Slot()
    def cancel(self):
        self._cancelled = True

    @QtCore.Slot()
    def run(self):
        n_success = 0
        n_failed = 0
        total = len(self.files)

        for i, f in enumerate(self.files):
            if self._cancelled:
                break
            self.fileStarted.emit(i, f.name)
            try:
                result = analyze_image(f, self.params)
                self.results.append(result)
                self.fileFinished.emit(i, f.name, result)
                n_success += 1
            except AnalysisError as exc:
                self.fileFailed.emit(i, f.name, str(exc))
                n_failed += 1
            except Exception as exc:  # noqa: BLE001 - surface any unexpected error, don't crash
                self.fileFailed.emit(i, f.name, f"Unexpected error: {exc}")
                n_failed += 1
            self.progress.emit(i + 1, total)

        self.finished.emit(n_success, n_failed)


def make_batch_thread(files, params):
    """Convenience factory: returns (thread, worker) already wired together.
    Caller is responsible for connecting result signals and calling
    thread.start()."""
    thread = QtCore.QThread()
    worker = BatchWorker(files, params)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(thread.quit)
    return thread, worker
