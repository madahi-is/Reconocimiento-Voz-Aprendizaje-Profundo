"""Agrupamiento exploratorio de grabaciones por rasgos acústicos y prosódicos."""

import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)
SR = 16_000
EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def stats(values, prefix):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        values = np.array([0.0])
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_range": float(np.ptp(values)),
        f"{prefix}_p25": float(np.percentile(values, 25)),
        f"{prefix}_p75": float(np.percentile(values, 75)),
    }


def extract_features(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    if len(y) < int(SR * 0.5):
        return None

    features = {"duration": len(y) / SR}
    f0, voiced, _ = librosa.pyin(
        y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=SR
    )
    f0v = f0[voiced] if voiced is not None else f0
    features.update(stats(f0v, "f0"))
    features["f0_slope"] = float(np.polyfit(np.arange(len(f0v)), f0v, 1)[0]) if len(f0v) > 1 else 0.0
    features["f0_delta_abs_mean"] = float(np.mean(np.abs(np.diff(f0v)))) if len(f0v) > 1 else 0.0
    features["voiced_ratio"] = float(np.mean(voiced)) if voiced is not None else 0.0

    rms = librosa.feature.rms(y=y)[0]
    features.update(stats(librosa.amplitude_to_db(rms + 1e-8), "rms_db"))
    onsets = librosa.onset.onset_detect(y=y, sr=SR)
    features["onset_rate"] = len(onsets) / max(features["duration"], 1e-8)
    features["pause_ratio"] = float(np.mean(rms < (0.1 * np.max(rms))))

    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13)
    delta = librosa.feature.delta(mfcc)
    for index in range(13):
        features[f"mfcc{index}_mean"] = float(np.mean(mfcc[index]))
        features[f"mfcc{index}_std"] = float(np.std(mfcc[index]))
        features[f"dmfcc{index}_mean"] = float(np.mean(delta[index]))
    features["centroid_mean"] = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=SR)))
    features["bandwidth_mean"] = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=SR)))
    features["rolloff_mean"] = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=SR)))
    features["zcr_mean"] = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    return features


def make_feature_table(audio_dir, max_files, cache_path):
    if cache_path.is_file():
        print(f"Usando caché: {cache_path}")
        return pd.read_csv(cache_path, index_col="archivo")
    files = sorted(p for p in audio_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if max_files > 0:
        files = files[:max_files]
    if not files:
        raise ValueError(f"No se encontraron audios compatibles en {audio_dir}")

    rows, names = [], []
    for path in tqdm(files, desc="Extrayendo rasgos"):
        try:
            features = extract_features(path)
            if features is not None:
                rows.append(features)
                names.append(path.name)
        except Exception as error:
            print(f"Omitido {path}: {error}")
    if len(rows) < 3:
        raise ValueError("Se necesitan al menos 3 grabaciones válidas para agrupar.")
    frame = pd.DataFrame(rows, index=names)
    frame.index.name = "archivo"
    frame.to_csv(cache_path, encoding="utf-8-sig")
    return frame


def preprocess(frame, variance):
    clean = frame.replace([np.inf, -np.inf], np.nan)
    clean = clean.fillna(clean.median()).fillna(0)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(clean)
    pca = PCA(n_components=variance, svd_solver="full", random_state=42)
    transformed = pca.fit_transform(scaled)
    print(f"PCA: {scaled.shape[1]} rasgos -> {transformed.shape[1]} componentes; "
          f"varianza acumulada {pca.explained_variance_ratio_.sum():.1%}")
    return clean, scaled, transformed, pca


def evaluate_labels(data, labels):
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return None, None
    return float(silhouette_score(data, labels)), float(davies_bouldin_score(data, labels))


def choose_k(data):
    upper = min(10, len(data) - 1)
    rows = []
    for k in range(2, upper + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(data)
        ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(data)
        sil_km, db_km = evaluate_labels(data, km.labels_)
        sil_ward, db_ward = evaluate_labels(data, ward.labels_)
        rows.append({"k": k, "inercia": km.inertia_, "sil_kmeans": sil_km,
                     "db_kmeans": db_km, "sil_ward": sil_ward, "db_ward": db_ward})
    results = pd.DataFrame(rows)
    if results.empty or results.sil_kmeans.isna().all():
        raise ValueError("No se pudo calcular una partición válida. Añade más audios.")
    return results


def save_plots(results, scaled, km_labels, ward_labels, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(results.k, results.inercia, "o-")
    axes[0].set(title="Método del codo (K-Means)", xlabel="k", ylabel="Inercia")
    axes[1].plot(results.k, results.sil_kmeans, "o-", label="K-Means")
    axes[1].plot(results.k, results.sil_ward, "s-", label="Ward")
    axes[1].set(title="Silueta (mayor es mejor)", xlabel="k")
    axes[1].legend()
    axes[2].plot(results.k, results.db_kmeans, "o-", label="K-Means")
    axes[2].plot(results.k, results.db_ward, "s-", label="Ward")
    axes[2].set(title="Davies-Bouldin (menor es mejor)", xlabel="k")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "seleccion_k.png", dpi=150)
    plt.close(fig)

    embedding = PCA(n_components=2, random_state=42).fit_transform(scaled)
    for labels, title, filename in ((km_labels, "K-Means", "clusters_kmeans.png"),
                                    (ward_labels, "Jerárquico Ward", "clusters_ward.png")):
        fig, ax = plt.subplots(figsize=(7, 6))
        points = ax.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap="tab10", s=22, alpha=.8)
        ax.legend(*points.legend_elements(), title="Cluster")
        ax.set(title=f"{title} en PCA 2D", xlabel="PC1", ylabel="PC2")
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=150)
        plt.close(fig)

    tree = linkage(scaled, method="ward")
    fig, ax = plt.subplots(figsize=(11, 5))
    dendrogram(tree, truncate_mode="lastp", p=30, no_labels=True, ax=ax)
    ax.set_title("Dendrograma de Ward (truncado)")
    fig.tight_layout()
    fig.savefig(out_dir / "dendrograma.png", dpi=150)
    plt.close(fig)


def validate_external(names, labels, meta_path, column):
    metadata = pd.read_csv(meta_path)
    file_col = next((col for col in ("filename", "file", "archivo") if col in metadata.columns), None)
    if file_col is None or column not in metadata.columns:
        raise ValueError("El CSV debe incluir la columna filename y la columna de evaluación indicada.")
    # El CSV del Speech Accent Archive guarda filename sin extensión; los audios
    # sí llevan .mp3. Comparar el nombre base permite emparejar ambos formatos.
    metadata["_key"] = metadata[file_col].astype(str).map(lambda value: Path(value).stem.casefold())
    lookup = metadata.drop_duplicates("_key").set_index("_key")[column]
    truth = pd.Series(
        [lookup.get(Path(name).stem.casefold(), np.nan) for name in names],
        index=range(len(names)),
    )
    mask = truth.notna().to_numpy(copy=True)
    if mask.sum() < 2 or truth[mask].nunique() < 2:
        print(f"Validación externa omitida: faltan etiquetas distintas en '{column}'.")
        return
    top = truth[mask].value_counts().head(6).index
    mask &= truth.isin(top).to_numpy()
    print(f"Validación externa (solo evaluación) vs. {column}, {mask.sum()} audios:")
    print("ARI:", round(adjusted_rand_score(truth[mask], labels[mask]), 4))
    print("NMI:", round(normalized_mutual_info_score(truth[mask], labels[mask]), 4))
    print(pd.crosstab(truth[mask], labels[mask], rownames=[column], colnames=["cluster"]))


def run(args):
    output = args.output or Path("corridas") / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = make_feature_table(args.audio_dir, args.max_files, out_dir / "caracteristicas.csv")
    print(f"Matriz de características: {frame.shape}")
    clean, scaled, projected, _ = preprocess(frame, args.varianza)
    selection = choose_k(projected)
    selection.to_csv(out_dir / "metricas_por_k.csv", index=False, encoding="utf-8-sig")
    print("\n" + selection.round(3).to_string(index=False))
    k = args.k or int(selection.loc[selection.sil_kmeans.idxmax(), "k"])
    if not 2 <= k < len(frame):
        raise ValueError(f"k debe estar entre 2 y {len(frame) - 1} para este dataset.")
    km = KMeans(n_clusters=k, n_init=50, random_state=42).fit(projected)
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(projected)
    print(f"\nk elegido: {k}")
    print(f"K-Means: silueta={evaluate_labels(projected, km.labels_)[0]:.3f}")
    print(f"Ward: silueta={evaluate_labels(projected, ward.labels_)[0]:.3f}")
    save_plots(selection, scaled, km.labels_, ward.labels_, out_dir)
    results = clean.copy()
    results["cluster_kmeans"] = km.labels_
    results["cluster_ward"] = ward.labels_
    results.to_csv(out_dir / "resultados_clusters.csv", encoding="utf-8-sig")
    config = vars(args).copy()
    config["audio_dir"] = str(args.audio_dir.resolve())
    config["output"] = str(out_dir)
    if config.get("meta"):
        config["meta"] = str(args.meta.resolve())
    (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.meta:
        validate_external(frame.index.tolist(), km.labels_, args.meta, args.columna)
    print(f"Resultados guardados en: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio_dir", type=Path, required=True, help="Carpeta con audios, también busca en subcarpetas")
    parser.add_argument("--meta", type=Path, help="CSV opcional para validación externa, nunca para entrenar")
    parser.add_argument("--columna", default="country", help="Columna de etiqueta del CSV (por defecto: country)")
    parser.add_argument("--max_files", type=int, default=600, help="Máximo de audios; 0 procesa todos")
    parser.add_argument("--k", type=int, help="Fijar número de clusters; por defecto se elige por silueta")
    parser.add_argument("--varianza", type=float, default=.90, help="Varianza explicada objetivo de PCA")
    parser.add_argument("--output", type=Path, help="Carpeta de salida (por defecto crea una corrida nueva)")
    args = parser.parse_args()
    if not args.audio_dir.is_dir():
        parser.error(f"No existe la carpeta de audios: {args.audio_dir}")
    if args.max_files < 0 or not 0 < args.varianza <= 1:
        parser.error("--max_files debe ser >= 0 y --varianza debe estar entre 0 y 1.")
    run(args)


if __name__ == "__main__":
    main()
