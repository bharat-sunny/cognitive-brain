"""File Watcher — auto re-indexes notes on save.

Uses watchdog to monitor the vault directory and trigger
re-ingestion when markdown files change.
"""
import time
import logging
import threading

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import VAULT_PATH

logger = logging.getLogger(__name__)


class NoteChangeHandler(FileSystemEventHandler):
    """Handles file system events for markdown files with debouncing."""

    def __init__(self, reindex_fn, debounce_sec: float = 5.0):
        super().__init__()
        self.reindex_fn = reindex_fn
        self.debounce_sec = debounce_sec
        self.pending = {}
        self._lock = threading.Lock()
        self._timer = None
        self._start_flush_timer()

    def _should_handle(self, path: str) -> bool:
        return path.endswith(".md") and not os.path.basename(path).startswith(".")

    def on_modified(self, event):
        if not event.is_directory and self._should_handle(event.src_path):
            with self._lock:
                self.pending[event.src_path] = time.time()

    def on_created(self, event):
        if not event.is_directory and self._should_handle(event.src_path):
            with self._lock:
                self.pending[event.src_path] = time.time()

    def on_deleted(self, event):
        if not event.is_directory and self._should_handle(event.src_path):
            logger.info(f"Note deleted: {event.src_path}")
            # Could remove from DB here, but skip for safety

    def _start_flush_timer(self):
        """Periodically flush pending changes."""
        self._flush_pending()
        self._timer = threading.Timer(self.debounce_sec, self._start_flush_timer)
        self._timer.daemon = True
        self._timer.start()

    def _flush_pending(self):
        """Process debounced file changes."""
        now = time.time()
        to_process = []

        with self._lock:
            ready = [
                path for path, ts in self.pending.items()
                if now - ts >= self.debounce_sec
            ]
            for path in ready:
                to_process.append(path)
                del self.pending[path]

        for path in to_process:
            try:
                logger.info(f"Re-indexing changed note: {path}")
                self.reindex_fn(path)
            except Exception as e:
                logger.error(f"Failed to re-index {path}: {e}")


def start_watcher(vault_path: str = None, reindex_fn=None):
    """Start watching the vault directory for changes.

    Args:
        vault_path: Path to watch. Defaults to config VAULT_PATH.
        reindex_fn: Function to call with filepath when a note changes.
    """
    vault = vault_path or str(VAULT_PATH)

    if reindex_fn is None:
        from ingestion.ingest import ingest_single_note
        reindex_fn = lambda path: ingest_single_note(path, vault)

    handler = NoteChangeHandler(reindex_fn)
    observer = Observer()
    observer.schedule(handler, vault, recursive=True)
    observer.daemon = True
    observer.start()
    logger.info(f"Watching vault for changes: {vault}")
    return observer


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    observer = start_watcher()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
