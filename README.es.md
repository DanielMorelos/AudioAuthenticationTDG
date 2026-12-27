# AudioAuthenticationTDG

[English](README.md)

Detecta y localiza empalmes en grabaciones de audio. Comprueba si los segmentos consecutivos de un archivo fueron grabados con el mismo celular, porque cada micrófono deja una huella en la señal. Es un prototipo de trabajo de grado (Universidad Industrial de Santander) pensado para apoyar el trabajo del peritaje.

![Distancia entre segmentos consecutivos de una grabación empalmada](assets/splice_detection.png)

*Empalme sintético de una grabación de iPhone 12 mini dentro de una de Huawei Nova 9. La distancia entre ventanas consecutivas tiene su pico en 27.5 s, por encima del umbral congelado. El corte real está en 28.1 s.*

## Resultados clave

- **96.2 %** de exactitud con k-NN (IC 95 %: 95.0 a 97.2) y **3.0 %** de EER por pares (1.3 a 4.5, dependiendo de la metrica usada) al distinguir celulares a partir de ventanas de 1 s, en dispositivos vistos en el entrenamiento.
- En audios empalmados de dispositivos vistos, el pico más alto de la curva de distancia cae a menos de 1 s del corte real en **76 de 100** audios de prueba (error mediano de 0.51 s).
- En dispositivos que el modelo nunca vio (MOBIPHONE), el AUC a nivel de audio es **0.999** y el pico cae a menos de 1 s del corte en los 100 audios empalmados. El umbral debe recalibrarse para ese dominio.
- Un audio de 75 s se analiza en **5.7 s en CPU**. El modelo tiene 912 576 parámetros.

## Demo

Notebook de Colab con pesos preentrenados (basta con CPU; una grabación de 88 s tarda unos 30 s en una instancia gratuita): [Abrir en Colab](https://colab.research.google.com/github/DanielMorelos/AudioAuthenticationTDG/blob/main/notebooks/demo.ipynb)

O en local:

```bash
git clone https://github.com/DanielMorelos/AudioAuthenticationTDG.git
cd AudioAuthenticationTDG
pip install -r requirements.txt
python src/inference.py --audio su_archivo.wav --weights weights/siamese_model.pth
```

El script guarda una figura con la curva de distancia y el pico más alto.

## Cómo funciona

El audio se divide en ventanas de 1 s. De cada ventana se calcula un espectrograma, que muestra cuánta energía hay en cada frecuencia a lo largo del tiempo. Se obtiene con la transformada de Fourier de tiempo corto (STFT), con la energía en escala logarítmica, y tiene 1025 frecuencias × 22 instantes de tiempo. Una CNN 2D de pesos compartidos (estructura siamesa) transforma cada ventana en un embedding de 64 dimensiones con norma L2 unitaria. La distancia entre los embeddings de ventanas consecutivas, con un salto de 0.25 s, produce una curva en el tiempo. El máximo de esa curva es la puntuación del audio. El audio se declara empalmado de forma automática si la puntuación supera un umbral calibrado por EER en validación y luego congelado. El empalme se localiza en el instante del pico. Como la salida es la curva completa, el perito también puede revisar los picos que sobresalen del resto de la curva aunque no superen el umbral. Si el análisis detallado indica que corresponden a un cambio de fuente, el audio puede considerarse empalmado. La conclusión es del perito, no del sistema. Esto es útil, por ejemplo, en dispositivos fuera del dominio de entrenamiento, donde el umbral no es transferible.

La red se entrena con CosFace usando solo segmentos no vocalizados y ruido de fondo (detectados con pYIN) del corpus POLIPHONE. Así el embedding describe el dispositivo y no al hablante ni las palabras.

![t-SNE de los embeddings por dispositivo](assets/tsne_devices.png)

*t-SNE de los embeddings de los 20 celulares de POLIPHONE, en entrenamiento y validación.*

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `src/training.py` | Clase `Trainer`: bucle de entrenamiento con scheduler, detención temprana, recorte de gradiente y checkpoints reanudables. |
| `src/eer_evaluation.py` | Evaluación a nivel de ventana y de audio (EER, FAR, FRR), generación de empalmes sintéticos, estrategias de localización (base, mediana, entropía), evaluación con empalmes de IA y reportes. |
| `src/inference.py` | Corre el modelo preentrenado sobre un audio y guarda una figura con la curva de distancia. |
| `notebooks/AudioSplicingAuthentication.ipynb` | Pipeline completo: carga de datos, partición, extracción de segmentos no vocalizados, validación cruzada, entrenamiento, calibración, evaluaciones finales, bootstrap y diagnósticos. Pensado para ejecutarse en Google Colab. |
| `src/audiosplicingauthentication.py` | El mismo notebook exportado como script. |
| `notebooks/demo.ipynb` | Demo en Colab con una grabación original y una empalmada. |
| `docs/anexos/` | Anexos del informe de tesis. |
| `weights/` | Pesos preentrenados (3.6 MB). |
| `assets/` | Figuras usadas en este README. |

## Datos

| Conjunto | Uso | Fuente |
|---|---|---|
| **POLIPHONE** (20 celulares, habla, 44.1 kHz) | Entrenamiento, validación y prueba | [Zenodo](https://doi.org/10.5281/zenodo.13903412) (CC BY 4.0) |
| **MOBIPHONE** | Dispositivos no vistos (generalización) | [liweigithub128/AudioDataset](https://github.com/liweigithub128/AudioDataset) |
| Empalmes y segmentos generados con IA | Evaluación con voz sintética | [BasededatosAutenticaciondeAudios](https://github.com/DanielMorelos/BasededatosAutenticaciondeAudios) |

El notebook descarga los subconjuntos necesarios (`original_recordings`, `ia_splicing_audio`, `ia_pure_audio`) con un *sparse checkout* del repositorio de datos. Los empalmes con IA se generaron con Silero VAD, Whisper y XTTS v2 (clonación de voz). La cadena de generación está descrita en el Anexo K del informe.

## Reproducir los resultados

Requisitos: Python 3.11+. Se recomienda GPU para entrenar. La inferencia funciona en CPU.

1. Copie `src/training.py` y `src/eer_evaluation.py` a `MyDrive/AudioAuthentication/`.
2. Abra `notebooks/AudioSplicingAuthentication.ipynb` en Colab y monte Google Drive.
3. Ajuste `output_path` y `run_name` en la sección de configuración.
4. Ejecute las celdas en orden. Los datos intermedios, checkpoints, modelo, tablas y figuras se guardan en Drive. El pipeline puede reanudarse si ya existen resultados (`SKIP_IF_KFOLD_COMPLETE`, `SKIP_IF_FINAL_MODEL_EXISTS`, `RESUME_FROM_CHECKPOINT`).

Uso directo del módulo de evaluación:

```python
from eer_evaluation import evaluate_eer_complete

results = evaluate_eer_complete(
    model=model, test_audios=test_audios, device_to_label=device_to_label,
    device=device, n_audios_test=200,
    sr=44100, n_fft=2048, hop_length_fft=2048,
    win_sec=1.0, hop_sec=0.25, top_db=30,
    fixed_threshold={"window": tau_w, "audio": tau_a},  # umbral congelado
    distance_metric="euclidean",
)
```

## Configuración y resultados

| Parámetro | Valor |
|---|---|
| Frecuencia de muestreo | 44.1 kHz |
| Ventana / salto (entrenamiento) | 1 s / 1 s (sin traslape) |
| Ventana / salto (evaluación) | 1 s / 0.25 s |
| STFT | `n_fft = 2048`, `hop = 2048`, ventana Hann, log-potencia + z-score por ventana |
| Embedding | 64 dimensiones, norma L2 |
| Pérdida | CosFace (`m = 0.2`, `s = 30`) |
| Optimizador | AdamW (`lr = 1e-3`, `weight decay = 1e-4`) |
| Lote | 128 (MPerClassSampler) |
| Métricas de distancia | Euclidiana, Manhattan, Mahalanobis (Ledoit-Wolf), SNR |
| Semilla | 42 |

| Resultado | Valor |
|---|---|
| Dispositivos vistos, exactitud k-NN | 96.19 % (IC 95 %: 95.02 a 97.24) |
| Dispositivos vistos, EER por pares (euclidiana) | 3.0 % (IC 95 %: 1.3 a 4.5) |
| Dispositivos vistos, EER por ventana (euclidiana) | 19.4 % |
| Dispositivos vistos, AUC a nivel de audio | 0.83 |
| Dispositivos vistos, EER por audio | 26.0 % euclidiana, 23.5 % Manhattan, 27.0 % SNR, 32.0 % Mahalanobis |
| Dispositivos vistos, pico a menos de 1 s del corte real | 76 de 100 audios (error mediano 0.51 s) |
| Dispositivos vistos, sobre el umbral y a menos de 1 s | 51 de 100 audios |
| Dispositivos no vistos, AUC a nivel de audio | 0.999 |
| Dispositivos no vistos, EER por audio (umbral propio) | 1.0 % euclidiana, 1.0 % Manhattan, 4.0 % Mahalanobis, 0.5 % SNR |
| Dispositivos no vistos, pico a menos de 1 s del corte real | 100 de 100 audios (error mediano 0.78 s) |
| Dispositivos no vistos, umbral congelado | ningún empalme marcado |
| Empalmes con IA, AUC a nivel de audio | 0.87 |
| Empalmes con IA, EER por audio | 20.7 % euclidiana (21 a 29 % según la métrica) |
| Empalmes con IA, pico a menos de 1 s del inicio del segmento insertado | 3 % de 162 audios (error mediano 17.6 s) |
| Parámetros / costo por ventana | 912 576 / ≈ 0.89 GMACs |
| Tiempo para 75 s de audio | 5.7 s en CPU (Intel Xeon a 2.0 GHz, 4 hilos), 0.55 s en GPU (Tesla T4), ambos en Google Colab |

Los umbrales se calibran una sola vez en validación y se congelan. "Umbral propio" significa el punto de EER calculado sobre el mismo conjunto evaluado, así que mide separabilidad.

Número de audios en cada evaluación a nivel de audio:
- Validación (calibración del umbral) y prueba con dispositivos vistos: 100 auténticos y 100 empalmados, cada una.
- Dispositivos no vistos (MOBIPHONE): 100 auténticos y 100 empalmados.
- Empalmes con IA: 200 auténticos y 162 empalmados.

El EER por pares usa 200 pares por clase. Las tablas completas y los intervalos de confianza están en el informe.

## Alcance y limitaciones

La salida es una curva de distancia en el tiempo que muestra dónde cambia la fuente de la grabación, y el perito la interpreta. El umbral de decisión es propio de cada dominio: en dispositivos fuera de POLIPHONE los picos siguen marcando los cortes, pero en una escala menor, así que el umbral debe recalibrarse. MOBIPHONE también difiere de POLIPHONE en ancho de banda, ruido y voces. El modelo se entrenó solo con cambios de fuente entre celulares reales, sin audio sintético. Aun así, detecta a nivel de audio los empalmes hechos con voz clonada por IA (EER cercano a 21 %), pero no logra localizarlos. Estudiar cómo la síntesis de voz afecta las huellas en las que se apoya el modelo quedó fuera del alcance del proyecto.

Los siguientes pasos naturales son dos: un sistema de autocalibración que ajuste el umbral con una pequeña muestra del nuevo dominio, y entrenar con empalmes de IA o combinar el modelo con un detector de voz sintética.

![El mismo modelo en dispositivos no vistos: cada corte produce un pico en una escala menor](assets/domain_shift.png)

*Grabación con cuatro empalmes entre dispositivos MOBIPHONE. Cada corte produce un pico, en una escala menor que en el dominio de entrenamiento.*

## Informe de tesis

*Autenticación de Evidencia de Audio y Detección de Empalmes entre Dispositivos mediante Aprendizaje de Métricas de Distancia sobre Segmentos de Voz No Vocalizados*, Universidad Industrial de Santander (2026). [Registro en el repositorio](https://noesis.uis.edu.co/handle/20.500.14071/48724).

## Referencias

- Salvi, D. et al. (2024). *POLIPHONE: A dataset for smartphone model identification from audio recordings.* Zenodo.
- Kotropoulos, C., & Samaras, S. (2014). *Mobile phone identification using recorded speech signals.* IEEE DSP.
- Wang, H. et al. (2018). *CosFace: Large margin cosine loss for deep face recognition.* CVPR.
- Leonzio, D. U. et al. (2023). *Audio splicing detection and localization based on acquisition device traces.* IEEE TIFS.
- Calderón Ardila, E. F. (2023). *Enfoque de aprendizaje de distancias para la detección de cambios de micrófono en archivos de audio.* UIS.

## Autores

Daniel Jeshua Morelos Villamizar, Mariana Aleán Rincón y Carlos Julio Solano Cala. Director: Franklin Alexander Sepúlveda Sepúlveda. Escuela de Ingenierías Eléctrica, Electrónica y Telecomunicaciones (E3T), Universidad Industrial de Santander.
