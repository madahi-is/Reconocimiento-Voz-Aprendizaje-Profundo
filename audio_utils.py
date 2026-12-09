"""Utilidades compartidas para preparar audios y organizar el dataset."""

from pathlib import Path
import re

import numpy as np
import soundfile as sf

SR = 16_000
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}


def dataset_label_and_speaker(relative_path):
    """Obtiene la clase y el hablante desde el nombre o la ruta del WAV."""
    relative_path = Path(relative_path)
    actor = next(
        (part for part in relative_path.parts[:-1] if re.fullmatch(r"Actor_\d{2}", part)),
        None,
    )
    codes = relative_path.stem.split("-")
    if actor and len(codes) == 7 and codes[0] == "03" and codes[1] == "01":
        if codes[2] not in RAVDESS_EMOTIONS:
            raise ValueError(f"Código de emoción RAVDESS desconocido en {relative_path.name}.")
        speaker = actor.split("_")[-1]
        if codes[-1] != speaker:
            raise ValueError(f"El actor de la carpeta no coincide con el nombre {relative_path.name}.")
        return RAVDESS_EMOTIONS[codes[2]], speaker

    if len(relative_path.parts) < 2:
        raise ValueError(
            f"El audio {relative_path} debe estar dentro de una carpeta de clase (y opcionalmente una de hablante)."
        )
    return relative_path.parts[0], relative_path.stem.split("_")[0]


def load_audio(path, dur=3.0):
    """Carga, convierte a mono y ajusta un WAV a la duración y frecuencia del modelo."""
    path = Path(path)
    try:
        y, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    except (RuntimeError, ValueError):
        import librosa

        y, sample_rate = librosa.load(path, sr=None, mono=True)
    if y.ndim > 1:
        y = np.mean(y, axis=1, dtype=np.float32)
    if sample_rate != SR:
        import librosa

        y = librosa.resample(y, orig_sr=sample_rate, target_sr=SR)
    n = int(round(dur * SR))
    if len(y) >= n:
        return y[:n].astype("float32", copy=False)
    return np.pad(y, (0, n - len(y))).astype("float32", copy=False)


def split_by_speaker(speakers, seed=42, train=0.70, val=0.15):
    """Divide el dataset por hablante en entrenamiento, validación y prueba."""
    speakers = np.asarray(speakers)
    unique = np.unique(speakers)
    if len(unique) < 3:
        raise ValueError(
            "Se necesitan al menos 3 hablantes distintos para separar train/val/test."
        )
    if not 0 < train < 1 or not 0 < val < 1 or train + val >= 1:
        raise ValueError("Las proporciones train y val deben ser positivas y sumar menos de 1.")

    rng = np.random.default_rng(seed)
    unique = rng.permutation(unique)
    n_train = min(max(1, round(len(unique) * train)), len(unique) - 2)
    n_val = min(max(1, round(len(unique) * val)), len(unique) - n_train - 1)
    train_speakers = unique[:n_train]
    val_speakers = unique[n_train:n_train + n_val]
    test_speakers = unique[n_train + n_val:]

    return tuple(
        np.flatnonzero(np.isin(speakers, group))
        for group in (train_speakers, val_speakers, test_speakers)
    )
