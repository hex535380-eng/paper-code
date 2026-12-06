"""Central filesystem locations for the project.

All modules resolve paths through these constants so that the directory layout
is declared in one place. The project root is the parent of this package.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

# Validated scientific engines.
ENGINES_DIR: Path = PROJECT_ROOT / "engines"
GENERATION_SUITE: Path = ENGINES_DIR / "generation_suite"
PROPERTY_ENGINE: Path = ENGINES_DIR / "property_model"

# User data and corpora.
DATA_DIR: Path = PROJECT_ROOT / "data"
LITERATURE_DIR: Path = PROJECT_ROOT / "literature"
PAPERS_DIR: Path = LITERATURE_DIR / "papers"
REFERENCE_CSV: Path = LITERATURE_DIR / "google_scholar_energetic_materials_2005_2018.csv"

# Persisted artifacts.
MODELS_DIR: Path = PROJECT_ROOT / "models"
PROPERTY_MODELS_DIR: Path = MODELS_DIR / "property_models"
GENERATOR_MODELS_DIR: Path = MODELS_DIR / "generators"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
INDEX_PATH: Path = OUTPUTS_DIR / "literature_index.pkl"
LONG_TERM_MEMORY_PATH: Path = OUTPUTS_DIR / "long_term_memory.sqlite"

# Configuration.
CONFIG_DIR: Path = PROJECT_ROOT / "config"
DEFAULT_CONFIG_PATH: Path = CONFIG_DIR / "default.yaml"


def ensure_runtime_dirs() -> None:
    """Create the writable artifact directories if they do not exist."""
    for directory in (
        OUTPUTS_DIR,
        PROPERTY_MODELS_DIR,
        GENERATOR_MODELS_DIR,
        PAPERS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
