"""Carregamento das notas fiscais usadas pelas três arquiteturas."""

import json
from pathlib import Path
from typing import List

from src.schemas.models import NFE

DATA_PATH: Path = Path(__file__).resolve().parents[1] / "data" / "notas_fiscais.json"


def load_transactions(path: Path = DATA_PATH) -> List[NFE]:
    records = json.loads(path.read_text(encoding="utf-8"))
    return [NFE.model_validate(record) for record in records]
