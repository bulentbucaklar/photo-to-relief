"""Test-wide setup: keep logs of test runs out of the user's own application log."""

from __future__ import annotations

import os
import tempfile

# Set before any application code configures logging.
os.environ.setdefault("PHOTO_TO_RELIEF_DATA_DIR", tempfile.mkdtemp(prefix="photo_to_relief_tests_"))
