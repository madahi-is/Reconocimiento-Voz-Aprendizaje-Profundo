# Reconocimiento de voz con aprendizaje profundo

Clasificación de voz por prosodia con tres arquitecturas: CNN sobre espectrogramas Mel, BiLSTM sobre descriptores acústicos y CNN-BiLSTM con atención temporal.

## Propósito y utilidad del modelo

El modelo analiza una grabación y estima a qué clase acústica del dataset pertenece: por ejemplo, habla normal o grito en RISC, o una emoción en RAVDESS. Aprende patrones de los espectrogramas Mel o de descriptores prosódicos y muestra puntuaciones Softmax para cada clase. Estas puntuaciones no están calibradas como probabilidades de confianza. El proyecto permite comparar CNN, BiLSTM y CNN-BiLSTM y evaluar su desempeño en hablantes que no participaron en el entrenamiento.

Su utilidad es apoyar la exploración de grabaciones y la comparación de patrones prosódicos entre clases. La salida es una predicción experimental basada en las etiquetas y grabaciones proporcionadas; no identifica por sí sola la identidad del hablante.

### Categorías de tono por F0

Además de la clase predicha por la red, el sistema estima la F0 mediana de cada audio mediante autocorrelación normalizada y lo clasifica como tono **bajo**, **normal** o **elevado**. Estos niveles se definen con los terciles de F0 mediana de los audios de entrenamiento y, por tanto, son relativos al corpus. La comparación por grupo usa las clases de las carpetas (como `normal` y `shout`) y presenta el porcentaje de audios de cada nivel entre aquellos con F0 detectable. En corpus con voces de distintos registros, estas categorías también pueden reflejar diferencias de rango vocal entre hablantes, no solo la emoción. La categoría F0 es un análisis complementario y no reemplaza la clase estimada por la red.

Cada corrida guarda `umbrales_tono.json`, `analisis_tono.csv` (categoría y F0 por audio) y `comparacion_tono.csv` (resumen por clase). En la interfaz, la pestaña **Tono (F0)** muestra el detalle por audio, la comparación por grupo y un gráfico.

## Datos

RAVDESS se reconoce directamente: el código de emoción se lee del nombre WAV y `Actor_XX` identifica al hablante. Sus ocho clases son `neutral`, `calm`, `happy`, `sad`, `angry`, `fearful`, `disgust` y `surprised`. Las particiones train/val/test se separan por actor. Al usar este corpus, la red predice emociones; las categorías de F0 son un análisis complementario y se comparan entre esas emociones.

Este corpus tiene 1.440 audios de 24 actores y dos frases. Cada clase salvo `neutral` tiene 192 audios; `neutral` tiene 96. La separación por actor mide generalización a voces no vistas, pero una prueba con tres actores (180 audios) puede variar bastante según qué actores queden reservados. Como las expresiones son actuadas y el vocabulario es limitado, el resultado no representa por sí solo el desempeño con habla espontánea.

El ZIP de RAVDESS Speech 16K está incluido en `data/RAVDESS_16k` mediante Git LFS. La interfaz permite elegirlo directamente como dataset; para usar el comando CLI, primero extráelo dentro de esa carpeta. Consulta el [registro del dataset](https://zenodo.org/records/11063852) y su [atribución/licencia](data/RAVDESS_16k/README.md).

El script recorre las carpetas de forma recursiva. La primera carpeta dentro de la ruta indicada se toma como clase y el identificador del hablante se obtiene del inicio del nombre del WAV (antes del primer guion bajo).

```text
speech/
├── normal/
│   └── f1/f1_n_01.wav
└── shout/
    └── f1/f1_s_01.wav
```

El dataset RISC del proyecto está organizado así y ofrece las clases `normal` y `shout`. La separación de entrenamiento, validación y prueba se hace por hablante para evitar que la misma voz aparezca en más de una partición. Se requieren al menos tres hablantes distintos.

## Instalación

Usa Python 3.10, 3.11 o 3.12 y crea un entorno virtual. Instala las dependencias con:

```bash
python -m pip install -r requirements.txt
```

TensorFlow puede requerir una instalación específica según el sistema operativo y el hardware. Consulta sus instrucciones oficiales si la instalación indicada en `requirements.txt` no está disponible para tu plataforma.

## Uso

Entrenar las tres arquitecturas:

```bash
python prosodia_dl.py train --data data/prosodia --arch all
```

Para usar el dataset RISC que está junto a este proyecto:

```bash
python prosodia_dl.py train --data ..\RISC\RISC\speech --arch all
```

Extrae `data\RAVDESS_16k\Audio_Speech_Actors_01-24_16k.zip` dentro de `data\RAVDESS_16k`. Luego entrena y compara las ocho clases:

```bash
python prosodia_dl.py train --data data\RAVDESS_16k\Audio_Speech_Actors_01-24_16k --arch all
```

La primera comparación con semilla 42 y separación por actor dio a CNN-BiLSTM 51,1 % de exactitud, 49,9 % de precisión macro y 46,8 % de F1 macro; BiLSTM obtuvo 40,6 % de exactitud y 36,9 % de F1 macro, y CNN 11,7 % y 5,8 %. Esa corrida recortó los audios a 3 s. El código actual conserva hasta 5,5 s porque 1.438 de los 1.440 WAV superan los 3 s.

En la corrida corregida con audios completos, la tabla fue:

| Modelo | Exactitud | Precisión macro | Recall macro | F1 macro |
| --- | ---: | ---: | ---: | ---: |
| CNN | 12,2 % | 3,1 % | 14,6 % | 5,0 % |
| BiLSTM | 18,3 % | 12,3 % | 17,2 % | 11,8 % |
| CNN-BiLSTM | 51,7 % | 53,0 % | 49,0 % | 48,2 % |

La tabla intermedia que daba 13,3 % en CNN y CNN-BiLSTM queda invalidada: un error en el banco Mel había dejado todas sus características en `-1`. El CNN-BiLSTM se mantiene como arquitectura inicial. Por clase, su recall de prueba fue 79 % para `angry`, 92 % `calm`, 50 % `disgust`, 46 % `fearful`, 46 % `happy`, 8 % `neutral`, 17 % `sad` y 54 % `surprised`. `neutral` y `sad` siguen siendo las clases más difíciles.

La evaluación usa una sola semilla y reserva tres actores para prueba; además, la elección de arquitectura se hizo tras comparar las métricas de ese mismo conjunto. El 51,7 % es un resultado de referencia de esta partición, no una estimación estable del desempeño general. Para una comparación más sólida, conviene evaluar con validación cruzada agrupada por actor y elegir la arquitectura solo con validación, dejando una prueba final independiente.

### Por qué cambia el resultado entre RISC y RAVDESS

La corrida archivada de RISC obtuvo 81,9 % de exactitud y 85,3 % de precisión macro con 5.000 audios de dos clases equilibradas (`normal` y `shout`), 50 hablantes y 700 audios de prueba. RAVDESS contiene 1.440 audios, ocho emociones y 24 actores; su prueba actual tiene 180 audios de tres actores. En ambos casos los hablantes de prueba quedan fuera de entrenamiento, así que la diferencia no viene de mezclar la misma voz entre particiones. RISC tiene más ejemplos y una tarea binaria con un contraste acústico fuerte; RAVDESS exige separar ocho emociones más parecidas entre sí. Por eso sus porcentajes no se comparan como si midieran la misma dificultad.

Entrenar solo una arquitectura:

```bash
python prosodia_dl.py train --data data/prosodia --arch cnn_lstm --epochs 60
```

Clasificar un audio usando un modelo entrenado:

```bash
python prosodia_dl.py predict --file audio.wav --arch cnn_lstm
```

El entrenamiento guarda los modelos `.keras`, la normalización de secuencias, las clases, una tabla CSV de resultados y matrices de confusión en el directorio actual. `cache_prosodia.npz` evita recalcular las características acústicas; usa `--recomputar` para regenerarla.

## Interfaz local

Después de instalar las dependencias, ejecuta `python interfaz.py` desde la
carpeta del proyecto. La interfaz usa Tkinter, incluido en la instalación
estándar de Python para Windows.

- Elige la carpeta de clases (por ejemplo, `..\RISC\RISC\speech`) o un ZIP
  con esa misma estructura. El ZIP puede tener carpetas contenedoras por encima
  de las clases. Mantén el identificador del hablante al inicio de cada WAV.
- Selecciona la arquitectura, las épocas y la semilla. El registro muestra el
  procesamiento de audio y las métricas por época.
- En Resultados y predicción puedes seleccionar una corrida, abrir sus curvas
  y matriz de confusión, exportar el CSV y clasificar un WAV.

Cada corrida queda en `corridas/` con su configuración, resumen del dataset,
registro, caché y resultados. Si se usa un ZIP, se guardan ahí sus WAV extraídos.
Los resultados anteriores se pueden abrir desde la carpeta del proyecto o su
carpeta superior. Las curvas están disponibles para las corridas nuevas.
