"""Progress bar utilities and original adversarial-training interface."""
import contextlib
import sys
from tqdm.contrib import DummyTqdmFile

@contextlib.contextmanager
def stream_redirect_tqdm():
    original = sys.stdout, sys.stderr
    try:
        sys.stdout, sys.stderr = map(DummyTqdmFile, original)
        yield original[0]
    finally:
        sys.stdout, sys.stderr = original
