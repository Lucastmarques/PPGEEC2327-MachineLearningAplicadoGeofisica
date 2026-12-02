"""Leitura verificável dos dados oficiais, sem depender da extração MATLAB."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import median_filter

BASE_URL = "http://utam.gg.utah.edu/Classes/ML/LAB1/Chapter.Book.Cluster/Chapter.Cluster1/"
ARCHIVE_SHA256 = "efbe8158eb8a5ebd1a17285ad1066821bb4641c15cd7bd9bdfb68691303c6eba"
DATA_SHA256 = "7c77928289913d08b47e4d49a5ae2348b750bbc0765fac6bd52493fa6cfdda7e"
SHAPE = (3521, 381)


def load_spectrum(root):
    """Retorna espectros bruto/filtrado e metadados; verifica ZIP e binário."""
    archive = Path(root) / "original/K_Means_Method.zip"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        # Verificar antes de gravar evita deixar um download incompleto no destino.
        with urlopen(BASE_URL + archive.name, timeout=60) as response:
            content = response.read()
        if sha256(content).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("O ZIP baixado não corresponde ao pacote de referência.")
        archive.write_bytes(content)
    content = archive.read_bytes()
    if sha256(content).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("SHA-256 incorreto para K_Means_Method.zip.")
    with ZipFile(BytesIO(content)) as zipped:
        binary = zipped.read("vel_spec.bin775")
    if sha256(binary).hexdigest() != DATA_SHA256:
        raise ValueError("SHA-256 incorreto para vel_spec.bin775.")
    if len(binary) != np.prod(SHAPE) * 4:
        raise ValueError("Dimensões inesperadas do espectro.")
    # MATLAB fread([nt, n_vel], 'float'): float32 little-endian, ordem de colunas.
    raw = np.frombuffer(binary, dtype="<f4").reshape(SHAPE, order="F").astype(np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("O espectro contém valores não finitos.")
    filtered = median_filter(raw, size=(3, 3), mode="constant", cval=0.0)
    return raw, filtered, {
        "archive_sha256": ARCHIVE_SHA256,
        "data_sha256": DATA_SHA256,
        "shape": list(SHAPE),
        "dtype_in_file": "little-endian float32, Fortran order",
    }


def threshold_mask(spectrum, percentile=90.0):
    """prctile(prctile(A,p),p): percentis MATLAB por coluna, depois entre colunas."""
    if not 0 <= percentile <= 100:
        raise ValueError("O percentil deve estar entre 0 e 100.")
    per_column = np.percentile(spectrum, percentile, axis=0, method="hazen")
    threshold = float(np.percentile(per_column, percentile, method="hazen"))
    return spectrum > threshold, threshold


def coordinates(mask):
    """Coordenadas (coluna, linha), base 1 e ordem do laço externo MATLAB ix."""
    columns, rows = np.nonzero(np.asarray(mask, dtype=bool).T)
    return np.column_stack((columns + 1, rows + 1)).astype(np.float64)


def physical_coordinates(points):
    """Índice 1 corresponde a 1400 m/s e 0,001 s, conforme os eixos do script."""
    points = np.asarray(points, dtype=np.float64)
    return np.column_stack((1400.0 + (points[:, 0] - 1.0) * 10.0, points[:, 1] * 0.001))
