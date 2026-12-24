"""Entry point for the Hugging Face Space: the project's own dashboard.

The Space holds no MLflow registry, so the dashboard falls back to
reports/candidate.joblib, which is uploaded next to this file.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from amr.dashboard import main  # noqa: E402

main()
