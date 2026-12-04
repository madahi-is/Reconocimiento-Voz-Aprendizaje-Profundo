# Arquitectura actual y alcance de la clasificación de voz

Revisión del 4 de diciembre de 2026. La base es el commit `8ec002c` de `agrupamiento-acentos-prosodia` del 2 de diciembre, el último por fecha del commit en la punta de las cuatro ramas remotas. `ML-prosodia` apunta a `2992e39` del 25 de noviembre. `main` y `modeloDeepLearning` apuntan a `a4b95b5` del 24 de noviembre. La rama local de estudio se llama `estudio/idioma-y-prosodia`.

## Qué hace el prototipo

El prototipo supervisado permite seleccionar una corrida, elegir un WAV y obtener puntuaciones para las clases de emisión vocal `normal` y `shout`. El prototipo es la aplicación que permite probar ese flujo. Un modelo entrenado es la arquitectura junto con los parámetros que aprendió de las grabaciones. La misma aplicación admite tres modelos candidatos. El caso de uso de predicción necesita los pesos guardados en un archivo Keras y el orden de clases de la misma corrida. En el modelo de secuencias también necesita los estadísticos de normalización. La base Git incluye el corpus y el código que genera estos artefactos.

## Responsabilidades y dirección de las dependencias

| Responsabilidad | Implementación que se puede seguir en el código |
|---|---|
| Recibir una acción | En `interfaz.py`, Tkinter pide archivos, selecciona una corrida y lanza un subproceso. En `prosodia_dl.py`, la CLI despacha los comandos `train` y `predict`. |
| Preparar un ejemplo | `audio_utils.py:load_audio` convierte a un canal y 16 kHz, conserva los primeros tres segundos y rellena con ceros si falta duración. `mel_fijo` y `secuencia`, en `prosodia_dl.py`, construyen las dos representaciones. |
| Ajustar y predecir | `prosodia_dl.py:train` separa los hablantes, estima la normalización, construye y ajusta la red. `predict` carga los artefactos, aplica las transformaciones del entrenamiento y presenta los resultados según el catálogo de clases. |
| Persistir y evaluar | En la misma unidad, `train` escribe los modelos y estadísticas; `evaluar` calcula matrices y métricas por clase. Las rutas relativas se resuelven desde la carpeta de ejecución. Tkinter crea una carpeta por corrida. |
| Explorar grupos acústicos | La subcarpeta `Agrupamiento-Acentos-Prosodia` tiene otra interfaz y otra CLI. Su módulo `agrupamiento_acentos.py` produce grupos y artefactos para un conjunto de grabaciones. |

En términos de arquitectura limpia se reconocen las fronteras entre presentación, casos de uso y persistencia, aunque algunas responsabilidades comparten archivos. En particular, el entrenamiento conoce Keras, librosa, el sistema de archivos y las métricas de scikit-learn. La predicción asume nombres concretos de artefactos. Una evolución de bajo impacto sería introducir una descripción de corrida que vincule la tarea, el orden de etiquetas, la versión de preprocesamiento y el modelo. La interfaz podría leer esa descripción al presentar los porcentajes. Los scripts y fuentes citados son las implementaciones actuales; la descripción de corrida es una propuesta.

## Del WAV a los porcentajes

Una muestra mono representa la amplitud de la señal en un instante. A 16.000 muestras por segundo se obtienen 48.000 valores en tres segundos. Para CNN e híbrido el código genera 64 bandas Mel, 301 instantes y un canal. Para la BiLSTM agrupa en 188 instantes y 19 descriptores por instante. Estos últimos comprenden el tono transformado, indicador de sonoridad, cambio del tono, energía logarítmica, cruces por cero, centroide y 13 coeficientes MFCC.

* **CNN**. Tres bloques de convolución, normalización por lote y reducción espacial extraen patrones locales del espectrograma. Un promedio global y dropout preceden a la salida.
* **BiLSTM**. Dos capas bidireccionales de 64 y 32 unidades por dirección procesan las secuencias de descriptores en ambos sentidos. Las estadísticas para estandarizar los descriptores provienen del entrenamiento.
* **CNN–BiLSTM con atención**. Los bloques convolucionales extraen patrones y la BiLSTM recorre los instantes resultantes. Una primera softmax distribuye peso entre instantes. La implementación multiplica cada vector por ese peso y aplica un promedio temporal; por tanto introduce un factor adicional de uno dividido por el número de instantes respecto de una suma ponderada. Otra softmax distribuye la puntuación entre las clases de emisión.

Una salida ilustrativa de 80 % normal y 20 % grito expresa preferencia relativa entre esas clases para el clip procesado. Para interpretar el porcentaje como frecuencia empírica de acierto se necesita evaluar calibración en datos reservados. Para saber qué parte de una grabación pertenece a cada idioma hacen falta predicciones por intervalos de voz y una regla para sumar duraciones.

## Qué se puede defender con los datos

La copia de RISC contiene 50 hablantes y 5.000 WAV repartidos por igual entre ambas emisiones. El informe identifica el japonés como lengua de los enunciados (PDF de 28 páginas, p. 19). La partición completa con semilla 42 asigna 35/8/7 hablantes y 3.500/800/700 grabaciones a entrenamiento, validación y prueba. La comparación por SHA-256 del PCM encontró 50 grupos de duplicados, cada uno con una muestra gritada de m9 y otra de m13. Ambos identificadores caen en entrenamiento con esa semilla y el corpus completo. Esa duplicación da peso repetido a ciertas emisiones. Para otras particiones conviene agrupar por identificador y huella antes del reparto y registrar el resultado.

El informe adjunto, pp. 25–26, describe un **piloto distinto** de 60 WAV y dos épocas. Se entrenó con 42 audios, se validó con 12 y se probó con seis de una persona. La BiLSTM acertó cuatro de seis e identificó un grito de tres. CNN e híbrido acertaron tres de seis y clasificaron todo como normal. Cada predicción cambia la exactitud en 16,7 puntos porcentuales. Una elección entre modelos requiere varias voces y una regla de selección fijada en validación. `train --arch all` evalúa en prueba cada arquitectura: seleccionar la ganadora mirando esa comparación comprometería el uso de esa prueba como evaluación final.

El informe auxiliar de agrupamiento, incluido en la subcarpeta del repositorio, describe 600 audios elegidos por orden de archivo. Sus 63 características se redujeron a 29 componentes principales con el 90,4 % de varianza retenida. Para dos grupos reportó siluetas de 0,271 en K-Means y de 0,295 en Ward. El resumen de ese documento afirma que faltaron etiquetas para la evaluación externa, mientras que la sección 5 informa 313 correspondencias, ARI de 0,0729 y NMI de 0,0642 frente al país. Debe armonizarse el resumen con la sección de resultados y conservar los registros de la corrida. El archivo institucional de acentos registra a personas de diferentes orígenes leyendo el mismo párrafo en inglés. El país o la lengua materna describe al hablante y tiene un significado distinto de la lengua del audio. [Método de recolección del Speech Accent Archive](https://accent.gmu.edu/about/)

## Qué falta para identificar el idioma

El objetivo propuesto para una siguiente iteración es identificar el idioma hablado en un clip que contenga voz y pertenezca al conjunto de idiomas admitidos. Hay que definir esos idiomas, anotar el idioma efectivamente pronunciado, representar varios hablantes y fuentes por idioma y separar por hablante y grabación original. Combinar RISC japonés y el archivo de acentos en inglés introduciría una confusión entre idioma y corpus: un modelo podría acertar reconociendo el canal o el texto de lectura.

Con una etiqueta de idioma por clip, las mismas familias de red admiten una salida softmax con una unidad por idioma. El cambio incluye aprender los parámetros con las nuevas etiquetas y documentar el orden de clases. Se puede comparar una referencia sencilla con las redes candidatas y elegir usando validación. El resultado final se informa en hablantes reservados, con matriz de confusión, F1 macro y número de ejemplos por idioma. Una prueba adicional con móviles, silencio y lenguas fuera del catálogo permite definir y evaluar una respuesta de abstención. Para grabaciones largas o con alternancia de idiomas se requiere segmentar voz y conservar los tiempos. La ruta actual solo usa el inicio del archivo.

## Verificación funcional en Mac

El 4 de diciembre de 2026 se ejecutaron las dos rutas de consola de este commit en un entorno temporal con Python 3.11.13, TensorFlow 2.22.0, Keras 3.16.0, NumPy 2.4.6, librosa 0.11.0 y scikit-learn 1.9.1.

1. Para prosodia se tomó la primera grabación de cada clase de f1, f2 y f3. Se ejecutó `train --arch all --epochs 1` con los seis WAV y la semilla 42. Se guardaron y volvieron a cargar tres archivos Keras. Se contaron 23.874 parámetros en CNN, 84.354 en BiLSTM y 319.555 en la híbrida.
2. Se ejecutó `predict` con cada archivo guardado y el mismo WAV externo al ajuste, `RISC/normal/f4/f4_n_01.wav`. Los tres modelos imprimieron dos porcentajes cuya suma, tras redondear, fue 100 %. CNN asignó 55,25 % a grito, BiLSTM asignó 55,90 % a normal y el híbrido asignó 50,31 % a normal. El resultado equivocado de CNN en este ejemplo ilustra la diferencia entre ejecutar el flujo y acertar la etiqueta. Estos valores describen una única prueba funcional, distinta del piloto académico.
3. Se verificó el ZIP con Git LFS y su directorio contiene 2.138 MP3. Se ejecutó la CLI de agrupamiento con seis MP3 de esa copia. Construyó seis filas de 63 rasgos, ajustó PCA y los dos algoritmos y escribió ocho archivos, entre tablas, configuración y gráficos. El alcance de esta verificación es el funcionamiento del recorrido. La evaluación académica de 600 grabaciones proviene del informe auxiliar.

La interfaz Tkinter y la calibración de los porcentajes quedan fuera del alcance de esta comprobación. En el clon se utilizó la copia de Git LFS instalada con GitHub Desktop para materializar el ZIP, con configuración local al repositorio.
