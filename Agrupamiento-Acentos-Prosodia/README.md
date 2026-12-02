# Agrupamiento de acentos y prosodia

Proyecto para explorar grabaciones de voz mediante agrupamiento no supervisado. Extrae rasgos de tono, intensidad, ritmo, MFCC y espectro; estandariza los datos, aplica PCA y compara K-Means con agrupamiento jerárquico de Ward.

Las etiquetas de país o acento no participan en la extracción, PCA ni agrupamiento. Si se proporciona un CSV, se usan únicamente al final para una evaluación externa opcional (ARI, NMI y tabla cruzada). Los clusters son grupos acústicos exploratorios; no equivalen por sí solos a una identificación lingüística de acentos.

## Requisitos e instalación

Usa Python 3.10, 3.11 o 3.12. Desde esta carpeta crea un entorno e instala las dependencias:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`librosa` necesita un decodificador de audio compatible con los formatos usados. WAV suele funcionar directamente; para MP3, FLAC, OGG o M4A instala FFmpeg si tu sistema lo requiere.

## Ejecución por consola

```powershell
python agrupamiento_acentos.py --audio_dir .\recordings\recordings --max_files 600
```

Para evaluar al final contra país, si el CSV contiene `filename` y `country`:

```powershell
python agrupamiento_acentos.py --audio_dir .\recordings\recordings --meta .\speakers_all.csv --columna country
```

También puedes fijar k y procesar todos los audios:

```powershell
python agrupamiento_acentos.py --audio_dir .\recordings\recordings --max_files 0 --k 5
```

El agrupamiento automático compara k de 2 a 10 (limitado por el tamaño del dataset) y elige el máximo de silueta de K-Means. Los rasgos y artefactos de cada corrida quedan bajo `corridas/`: tabla de rasgos, etiquetas de ambos algoritmos, métricas, gráficos de selección de k, proyecciones 2D y dendrograma. La caché de rasgos se guarda por corrida.

## Interfaz local

Ejecuta `python interfaz.py` o abre `Abrir interfaz.cmd`. Elige la carpeta con grabaciones; la búsqueda incluye subcarpetas. Puedes limitar el número de audios, fijar k y adjuntar el CSV de evaluación externa. Usa «Abrir corridas» para ver registros y resultados.

Formatos admitidos: WAV, MP3, FLAC, OGG y M4A. Se requieren al menos tres grabaciones utilizables. Dataset sugerido: Speech Accent Archive (`recordings/recordings` y `speakers_all.csv`).

## Dataset incluido con Git LFS

La rama del proyecto incluye `speech-accent-archive.zip` mediante Git LFS. Después de clonar, descarga el archivo grande y extráelo desde PowerShell:

```powershell
git lfs pull
Expand-Archive .\speech-accent-archive.zip -DestinationPath .\accent_data
```

La carpeta `accent_data/` queda fuera de Git; el ZIP versionado es la copia compartida del dataset. Para que Git LFS descargue el archivo, instala Git LFS antes de clonar o ejecutar `git lfs pull`.
