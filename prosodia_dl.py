"""Entrenamiento y predicción con modelos CNN, BiLSTM y CNN-BiLSTM para audio."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from audio_utils import SR, dataset_label_and_speaker, load_audio, split_by_speaker

DUR = 5.5                      # conserva las grabaciones RAVDESS completas (máximo observado: 5.27 s)
N_MELS, HOP_MEL = 64, 160      # 5.5 s -> 551 frames Mel
HOP_SEQ = 256                  # 16 ms por frame en la secuencia de descriptores
T_SEQ = int(DUR * SR / HOP_SEQ) + 1   # 344 frames
N_FEAT = 19
NIVELES_TONO = ("bajo", "normal", "elevado")
# Secuencia: F0, sonoridad, energía, rasgos espectrales y 13 MFCC.


# --------------------------------------------------------------------------- features
def mel_fijo(y, n_frames=None):
    """Calcula el espectrograma Mel de tamaño fijo que usan CNN y CNN-BiLSTM."""
    if n_frames is None:
        n_frames = int(round(DUR * SR / HOP_MEL)) + 1
    frames = _marcos_centrados(y, 512, HOP_MEL, n_frames)
    ventana = np.hanning(513)[:-1].astype("float32")
    potencia = np.abs(np.fft.rfft(frames * ventana, n=512, axis=1)) ** 2
    filtros = _filtros_mel(512, N_MELS)
    mel = potencia @ filtros.T
    S = np.clip(10.0 * np.log10(np.maximum(mel, 1e-10)), -80.0, 20.0)
    return ((S.T + 30.0) / 50.0)[..., None].astype("float32")


def _fijar(v, n):
    """Ajusta un vector a una cantidad fija de valores."""
    return v[:n] if len(v) >= n else np.pad(v, (0, n - len(v)))


def _marcos_centrados(y, frame_length, hop_length, n_frames):
    """Divide la señal en ventanas solapadas para calcular características por frame."""
    mitad = frame_length // 2
    padded = np.pad(y, (mitad, mitad))
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame_length)[::hop_length]
    frames = frames[:n_frames].astype("float32", copy=True)
    if len(frames) < n_frames:
        frames = np.pad(frames, ((0, n_frames - len(frames)), (0, 0)))
    return frames


def _filtros_mel(n_fft, n_mels):
    """Construye el banco de filtros Mel usado en los espectrogramas."""
    f_sp = 200.0 / 3
    logstep = np.log(6.4) / 27.0

    def hz_a_mel(f):
        f = np.asarray(f, dtype="float64")
        m = f / f_sp
        log = f >= 1000.0
        m[log] = 15.0 + np.log(f[log] / 1000.0) / logstep
        return m

    def mel_a_hz(m):
        m = np.asarray(m, dtype="float64")
        f = f_sp * m
        log = m >= 15.0
        f[log] = 1000.0 * np.exp(logstep * (m[log] - 15.0))
        return f

    puntos_mel = np.linspace(hz_a_mel([0.0])[0], hz_a_mel([SR / 2])[0], n_mels + 2)
    puntos_hz = mel_a_hz(puntos_mel)
    frecuencias = np.linspace(0.0, SR / 2, n_fft // 2 + 1)
    rampas = puntos_hz[None, :] - frecuencias[:, None]
    abajo = -rampas[:, :-2] / (puntos_hz[1:-1] - puntos_hz[:-2])[None, :]
    arriba = rampas[:, 2:] / (puntos_hz[2:] - puntos_hz[1:-1])[None, :]
    filtros = np.maximum(0.0, np.minimum(abajo, arriba)).T
    filtros *= (2.0 / (puntos_hz[2:] - puntos_hz[:-2]))[:, None]
    return filtros.astype("float32")


def _estimar_f0(y, n_frames, frame_length=1024, hop_length=HOP_SEQ):
    """Estima la frecuencia fundamental (F0) y detecta frames con voz."""
    ventanas = _marcos_centrados(y, frame_length, hop_length, n_frames)
    ventanas -= ventanas.mean(axis=1, keepdims=True)
    energia = np.mean(ventanas * ventanas, axis=1)
    ventanas *= np.hanning(frame_length).astype("float32")
    espectro = np.fft.rfft(ventanas, n=frame_length * 2, axis=1)
    autocorr = np.fft.irfft(espectro * espectro.conj(), n=frame_length * 2, axis=1)
    autocorr = autocorr[:, :frame_length]
    autocorr /= np.maximum(autocorr[:, :1], 1e-10)

    lag_min = max(1, int(SR / 500))
    lag_max = min(frame_length - 2, int(SR / 65))
    candidatos = autocorr[:, lag_min:lag_max + 1]
    indices = np.argmax(candidatos, axis=1)
    lag = indices + lag_min
    filas = np.arange(n_frames)
    pico = autocorr[filas, lag]
    izq = autocorr[filas, np.maximum(lag - 1, 0)]
    der = autocorr[filas, np.minimum(lag + 1, frame_length - 1)]
    denominador = izq - 2 * pico + der
    ajuste = np.divide(0.5 * (izq - der), denominador,
                       out=np.zeros_like(pico), where=np.abs(denominador) > 1e-8)
    lag_refinado = lag + np.clip(ajuste, -0.5, 0.5)
    f0 = SR / lag_refinado
    voz = (energia > 1e-8) & (pico >= 0.30)
    f0 = np.where(voz, f0, np.nan).astype("float32")
    return f0, voz


def secuencia(y, n_frames=T_SEQ):
    """Calcula la secuencia de rasgos acústicos que recibe la BiLSTM."""
    f0, voz = _estimar_f0(y, n_frames)
    logf0 = np.where(voz, np.log2(np.where(voz, f0, 100.0) / 100.0), 0.0)
    frames = _marcos_centrados(y, 1024, HOP_SEQ, n_frames)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    zcr = np.mean((frames[:, 1:] >= 0) != (frames[:, :-1] >= 0), axis=1)
    ventana = np.hanning(1025)[:-1].astype("float32")
    magnitud = np.abs(np.fft.rfft(frames * ventana, n=1024, axis=1))
    frecuencias = np.fft.rfftfreq(1024, 1 / SR)
    cen = (magnitud @ frecuencias) / (np.sum(magnitud, axis=1) + 1e-10) / (SR / 2)
    filtros = _filtros_mel(1024, 128)
    mel = (magnitud ** 2) @ filtros.T
    log_mel = 10.0 * np.log10(np.maximum(mel, 1e-10))
    n_mels = log_mel.shape[1]
    ordenes = np.arange(13)[:, None]
    muestras = np.arange(n_mels)[None, :]
    base_dct = np.cos(np.pi / n_mels * (muestras + 0.5) * ordenes)
    base_dct[0] *= np.sqrt(1 / n_mels)
    base_dct[1:] *= np.sqrt(2 / n_mels)
    mfcc = (log_mel @ base_dct.T).T
    filas = [logf0, voz.astype(float), np.r_[0.0, np.diff(logf0)], np.log10(rms + 1e-5), zcr, cen]
    filas = [_fijar(f, n_frames) for f in filas] + [_fijar(m, n_frames) for m in mfcc]
    f0_mediana = float(np.median(f0[voz])) if np.any(voz) else np.nan
    return np.stack(filas, axis=1).astype("float32"), f0_mediana


def categorizar_tono(f0_mediana, umbral_bajo, umbral_elevado):
    """Clasifica el tono como bajo, normal o elevado usando los umbrales guardados."""
    if not np.isfinite(f0_mediana):
        return "sin voz detectada"
    if f0_mediana <= umbral_bajo:
        return "bajo"
    if f0_mediana <= umbral_elevado:
        return "normal"
    return "elevado"


def guardar_analisis_tono(f0_mediana, etiquetas, hablantes, archivos, indices_train, salida):
    """Guarda las categorías F0 por audio y su resumen para cada clase."""
    f0_mediana = np.asarray(f0_mediana, dtype=float)
    f0_entrenamiento = f0_mediana[indices_train]
    f0_entrenamiento = f0_entrenamiento[np.isfinite(f0_entrenamiento)]
    if f0_entrenamiento.size < 3:
        raise ValueError("Se necesitan al menos 3 audios con voz detectable para categorizar el tono por F0.")

    umbral_bajo, umbral_elevado = np.quantile(f0_entrenamiento, [1 / 3, 2 / 3])
    umbrales = {
        "metodo": "terciles de F0 mediana del conjunto de entrenamiento",
        "f0_bajo_hasta_hz": float(umbral_bajo),
        "f0_normal_hasta_hz": float(umbral_elevado),
    }
    (salida / "umbrales_tono.json").write_text(
        json.dumps(umbrales, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    niveles = [categorizar_tono(valor, umbral_bajo, umbral_elevado) for valor in f0_mediana]
    detalle = pd.DataFrame({
        "archivo": archivos,
        "grupo": etiquetas,
        "hablante": hablantes,
        "f0_mediana_hz": f0_mediana,
        "categoria_tono": niveles,
    })
    detalle.to_csv(salida / "analisis_tono.csv", index=False, encoding="utf-8-sig")

    validos = detalle[detalle["categoria_tono"].isin(NIVELES_TONO)]
    conteos = pd.crosstab(validos["grupo"], validos["categoria_tono"]).reindex(
        columns=NIVELES_TONO, fill_value=0
    )
    resumen = conteos.copy()
    resumen.insert(0, "audios_con_f0", conteos.sum(axis=1))
    for nivel in NIVELES_TONO:
        resumen[f"{nivel}_porcentaje"] = (
            conteos[nivel].div(conteos.sum(axis=1).replace(0, np.nan)).mul(100).fillna(0).round(2)
        )
    f0_por_grupo = validos.groupby("grupo")["f0_mediana_hz"].median().rename("f0_mediana_grupo_hz")
    resumen = resumen.join(f0_por_grupo).reset_index()
    resumen.to_csv(salida / "comparacion_tono.csv", index=False, encoding="utf-8-sig")
    print("\nComparación de categorías F0 por grupo (porcentajes dentro de cada grupo):")
    columnas = ["grupo", "audios_con_f0", "bajo_porcentaje", "normal_porcentaje", "elevado_porcentaje"]
    print(resumen[columnas].to_string(index=False))
    print(
        "Umbrales relativos al entrenamiento: bajo <= "
        f"{umbral_bajo:.1f} Hz; normal <= {umbral_elevado:.1f} Hz; elevado > {umbral_elevado:.1f} Hz."
    )


def construir_dataset(data, cache, recomputar=False):
    """Prepara las características y etiquetas del corpus, usando caché si sirve."""
    raiz = Path(data).resolve()
    if not raiz.is_dir():
        raise FileNotFoundError(f"No existe el directorio de datos: {raiz}")
    archivos = sorted(raiz.rglob("*.wav"))
    huella = hashlib.sha256(Path(__file__).read_bytes())
    huella.update(Path(__file__).with_name("audio_utils.py").read_bytes())
    huella.update(str(raiz).encode())
    for archivo in archivos:
        info = archivo.stat()
        huella.update(repr((str(archivo.relative_to(raiz)), info.st_size, info.st_mtime_ns)).encode())
    clave = huella.hexdigest()
    if Path(cache).exists() and not recomputar:
        with np.load(cache) as d:
            if "clave" in d and d["clave"].item() == clave:
                print("Caracter?sticas cargadas desde la cach?.")
                return d["mel"], d["seq"], d["labels"], d["spk"], d["f0_mediana"], d["archivos"]
    mel, seq, labels, spk, f0_mediana, nombres = [], [], [], [], [], []
    if not archivos:
        raise ValueError(f"No hay carpetas de clases dentro de {raiz}")
    conteo = {}
    for i, f in enumerate(archivos, 1):
        if i == 1 or i % 50 == 0 or i == len(archivos):
            print(f"Procesando audio {i}/{len(archivos)}")
        relativo = f.relative_to(raiz)
        clase, hablante = dataset_label_and_speaker(relativo)
        y = load_audio(f, dur=DUR)
        descriptores, f0 = secuencia(y)
        mel.append(mel_fijo(y)); seq.append(descriptores); f0_mediana.append(f0)
        labels.append(clase); spk.append(hablante); nombres.append(relativo.as_posix())
        conteo[clase] = conteo.get(clase, 0) + 1
    for clase, cantidad in sorted(conteo.items()):
        print(f"  {clase}: {cantidad} audios listos")
    mel, seq, labels, spk, f0_mediana, nombres = map(np.array, (mel, seq, labels, spk, f0_mediana, nombres))
    np.savez_compressed(cache, mel=mel, seq=seq, labels=labels, spk=spk,
                        f0_mediana=f0_mediana, archivos=nombres, clave=clave)
    return mel, seq, labels, spk, f0_mediana, nombres


# --------------------------------------------------------------------------- modelos
def _keras():
    """Carga las clases de Keras usadas para construir y entrenar las redes."""
    from tensorflow import keras
    return keras, keras.layers


def _compilar(m):
    """Configura el optimizador y la función de pérdida de clasificación."""
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def _bloques_conv(x, L):
    """Aplica los bloques convolucionales compartidos por las CNN."""
    for f in (16, 32, 64):
        x = L.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = L.BatchNormalization()(x)
        x = L.MaxPool2D(2)(x)
    return x


def build_cnn(shape, n):
    """Construye la CNN que clasifica espectrogramas Mel."""
    keras, L = _keras()
    inp = L.Input(shape)
    x = _bloques_conv(inp, L)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.3)(x)
    return _compilar(keras.Model(inp, L.Dense(n, activation="softmax")(x)))


def build_lstm(shape, n):
    """Construye la BiLSTM que clasifica secuencias de características acústicas."""
    keras, L = _keras()
    inp = L.Input(shape)
    x = L.Bidirectional(L.LSTM(64, return_sequences=True))(inp)
    x = L.Dropout(0.3)(x)
    x = L.Bidirectional(L.LSTM(32))(x)
    x = L.Dropout(0.3)(x)
    return _compilar(keras.Model(inp, L.Dense(n, activation="softmax")(x)))


def build_cnn_lstm(shape, n):
    """Construye la red híbrida CNN-BiLSTM con atención temporal."""
    keras, L = _keras()
    inp = L.Input(shape)
    x = _bloques_conv(inp, L)                                  # (freq, tiempo, canales)
    x = L.Permute((2, 1, 3))(x)                                # (tiempo, freq, canales)
    x = L.Reshape((x.shape[1], x.shape[2] * x.shape[3]))(x)
    x = L.Bidirectional(L.LSTM(64, return_sequences=True))(x)
    w = L.Softmax(axis=1)(L.Dense(1, activation="tanh")(x))    # Atención sobre los frames.
    x = L.GlobalAveragePooling1D()(L.Multiply()([x, w]))
    x = L.Dropout(0.3)(x)
    return _compilar(keras.Model(inp, L.Dense(n, activation="softmax")(x)))


# Arquitectura -> tipo de entrada y constructor de modelo.
ARQ = {"cnn": ("mel", build_cnn), "lstm": ("seq", build_lstm), "cnn_lstm": ("mel", build_cnn_lstm)}


# --------------------------------------------------------------------------- entrenamiento
def evaluar(nombre, model, X, y, clases):
    """Calcula métricas y guarda la matriz de confusión del modelo."""
    pred = model.predict(X, verbose=0).argmax(1)
    idx = list(range(len(clases)))
    print(f"\n=== {nombre} (hablantes no vistos) ===")
    print(classification_report(y, pred, labels=idx, target_names=clases, zero_division=0))
    rep = classification_report(y, pred, labels=idx, target_names=clases,
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(y, pred, labels=idx)
    ConfusionMatrixDisplay(cm, display_labels=clases).plot(cmap="Blues", xticks_rotation=30)
    plt.title(nombre); plt.tight_layout()
    plt.savefig(f"matriz_confusion_{nombre}.png", dpi=150); plt.close()
    return {"modelo": nombre, "exactitud": rep["accuracy"],
            "precision_macro": rep["macro avg"]["precision"],
            "recall_macro": rep["macro avg"]["recall"],
            "f1_macro": rep["macro avg"]["f1-score"], "parametros": model.count_params()}


def train(a):
    """Entrena las arquitecturas seleccionadas y guarda sus resultados."""
    keras, _ = _keras()
    keras.utils.set_random_seed(a.seed)
    mel, seq, labels, spk, f0_mediana, archivos = construir_dataset(a.data, a.cache, a.recomputar)
    clases = sorted(set(labels))
    y = np.array([clases.index(l) for l in labels])

    # La separación por hablante reserva voces completas para validación y prueba.
    tr, va, te = split_by_speaker(spk, seed=a.seed)
    guardar_analisis_tono(f0_mediana, labels, spk, archivos, tr, Path.cwd())
    print(f"{len(y)} audios | {len(set(spk))} hablantes | train={len(tr)} val={len(va)} test={len(te)}")
    print("Distribución:", dict(zip(*np.unique(labels, return_counts=True))))

    faltantes = sorted(set(y) - set(y[tr]))
    if faltantes:
        nombres = [clases[i] for i in faltantes]
        raise ValueError(
            "El conjunto train no contiene ejemplos de todas las clases "
            f"({', '.join(nombres)}). Añade hablantes o ajusta los datos."
        )

    # La normalización de secuencias se ajusta con entrenamiento y luego se reutiliza.
    mu = seq[tr].reshape(-1, N_FEAT).mean(0)
    sd = seq[tr].reshape(-1, N_FEAT).std(0) + 1e-6
    seq_n = (seq - mu) / sd
    np.savez("norm_seq.npz", mu=mu, sd=sd)
    json.dump(clases, open("clases_prosodia.json", "w"))

    pesos = compute_class_weight("balanced", classes=np.arange(len(clases)), y=y[tr])
    cw = dict(enumerate(pesos))
    datos = {"mel": mel, "seq": seq_n}

    resultados = []
    for nombre in (ARQ if a.arch == "all" else [a.arch]):
        entrada, builder = ARQ[nombre]
        X = datos[entrada]
        model = builder(X.shape[1:], len(clases))
        print(f"Entrenando {nombre}")
        # La parada temprana usa validación; la evaluación final usa prueba.
        historial = model.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=a.epochs, batch_size=32,
                  class_weight=cw, verbose=2,
                  callbacks=[keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])
        pd.DataFrame(historial.history, index=range(1, len(historial.epoch) + 1)).rename_axis(
            "epoca"
        ).to_csv(f"historial_{nombre}.csv", index_label="epoca")
        resultados.append(evaluar(nombre, model, X[te], y[te], clases))
        destino = Path(f"modelo_prosodia_{nombre}.keras")
        temporal = destino.with_name(f".{destino.stem}.pendiente.keras")
        model.save(temporal)
        temporal.replace(destino)

    tabla = pd.DataFrame(resultados).round(3)
    print("\n=== Comparación ===\n", tabla.to_string(index=False))
    tabla.to_csv("comparacion_modelos.csv", index=False)


def predict(a):
    """Clasifica un WAV con los artefactos guardados de la corrida."""
    keras, _ = _keras()
    model = keras.models.load_model(f"modelo_prosodia_{a.arch}.keras")
    clases = json.load(open("clases_prosodia.json"))
    if ARQ[a.arch][0] == "mel":
        n_frames = int(model.input_shape[2])
        duracion = (n_frames - 1) * HOP_MEL / SR
    else:
        n_frames = int(model.input_shape[1])
        duracion = (n_frames - 1) * HOP_SEQ / SR
    y = load_audio(a.file, dur=duracion)
    if ARQ[a.arch][0] == "seq":
        descriptores, f0_mediana = secuencia(y, n_frames=n_frames)
    else:
        f0, _ = _estimar_f0(y, n_frames=T_SEQ)
        f0_mediana = float(np.nanmedian(f0)) if np.any(np.isfinite(f0)) else np.nan
    umbrales_path = Path("umbrales_tono.json")
    if umbrales_path.is_file():
        umbrales = json.loads(umbrales_path.read_text(encoding="utf-8"))
        tono = categorizar_tono(f0_mediana, umbrales["f0_bajo_hasta_hz"], umbrales["f0_normal_hasta_hz"])
        f0_texto = f"{f0_mediana:.1f} Hz" if np.isfinite(f0_mediana) else "no detectable"
        print(f"\nF0 mediana: {f0_texto} | Categoría de tono: {tono}")
    else:
        print("\nCategoría de tono F0 no disponible: falta umbrales_tono.json de la corrida de entrenamiento.")
    if ARQ[a.arch][0] == "mel":
        x = mel_fijo(y, n_frames=int(model.input_shape[2]))[None]
    else:
        n = np.load("norm_seq.npz")
        x = ((descriptores - n["mu"]) / n["sd"])[None]
    p = model.predict(x, verbose=0)[0]
    print("\nPuntajes Softmax (no calibrados):")
    for c, v in sorted(zip(clases, p), key=lambda t: -t[1]):
        print(f"{c:22s} {v:.2%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="data/prosodia", help="Raíz del dataset: carpetas por clase o RAVDESS.")
    t.add_argument("--arch", choices=["all", *ARQ], default="all", help="Arquitectura a entrenar o 'all' para compararlas.")
    t.add_argument("--cache", default="cache_prosodia.npz", help="Archivo de características reutilizable.")
    t.add_argument("--recomputar", action="store_true", help="Ignora la caché y recalcula características.")
    t.add_argument("--epochs", type=int, default=60, help="Máximo de épocas; la parada temprana puede terminar antes.")
    t.add_argument("--seed", type=int, default=42, help="Semilla para inicialización y separación por hablante.")
    p = sub.add_parser("predict")
    p.add_argument("--file", required=True, help="WAV que se quiere clasificar.")
    p.add_argument("--arch", choices=list(ARQ), default="cnn_lstm", help="Arquitectura guardada que se va a cargar.")
    args = ap.parse_args()
    {"train": train, "predict": predict}[args.cmd](args)
