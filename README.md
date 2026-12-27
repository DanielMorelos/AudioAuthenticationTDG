# AudioAuthenticationTDG

[Español](README.es.md)

Detects and locates splices in audio recordings. It checks whether consecutive segments of a file were recorded by the same phone, since each microphone leaves a trace in the signal. It is a thesis prototype (Universidad Industrial de Santander) meant to support forensic examination work.

![Distance between consecutive segments of a spliced recording](assets/splice_detection.png)

*Synthetic splice from an iPhone 12 mini recording into a Huawei Nova 9 recording. The distance between consecutive windows peaks at 27.5 s, above the frozen threshold. The real cut is at 28.1 s.*

## Key results

- **96.2 %** k-NN accuracy (95 % CI 95.0 to 97.2) and **3.0 %** pairwise EER (95 % CI 1.3 to 4.5) when telling phones apart from 1 s windows, on devices seen in training.
- On spliced audio from seen devices, the highest peak of the distance curve falls within 1 s of the real cut in **76 of 100** test audios (median error 0.51 s).
- On devices the model never saw (MOBIPHONE), the audio-level AUC is **0.999** and the peak falls within 1 s of the cut in all 100 spliced audios. The threshold has to be recalibrated for that domain.
- A 75 s recording is analyzed in **5.7 s on CPU**. The model has 912,576 parameters.

## Demo

Colab notebook with pretrained weights (CPU is enough; an 88 s recording takes about 30 s on a free instance): [Open in Colab](https://colab.research.google.com/github/DanielMorelos/AudioAuthenticationTDG/blob/main/notebooks/demo.ipynb)

Or locally:

```bash
git clone https://github.com/DanielMorelos/AudioAuthenticationTDG.git
cd AudioAuthenticationTDG
pip install -r requirements.txt
python src/inference.py --audio your_file.wav --weights weights/siamese_model.pth
```

## How it works

The audio is split into 1 s windows. For each window, a spectrogram is computed: it shows how much energy there is at each frequency over time. It comes from the short-time Fourier transform (STFT), with energy on a logarithmic scale, and has 1025 frequency bins × 22 time frames. A 2D CNN with shared weights (a Siamese structure) maps each window to a 64-dimensional embedding with unit L2 norm. The distance between embeddings of consecutive windows, with a 0.25 s hop, gives a curve over time. The maximum of that curve is the score of the audio. The audio is automatically declared spliced if the score exceeds a threshold calibrated by EER on validation data and then frozen. The splice is located at the time of the peak. Since the output is the full curve, the examiner can also review peaks that stand out from the rest of the curve even if they stay below the threshold. If a detailed analysis shows that such a peak is a change of source, the audio can be considered spliced. The conclusion belongs to the examiner, not to the system. This is useful, for example, on devices outside the training domain, where the threshold is not transferable.

The network is trained with CosFace, using only unvoiced segments and background noise (detected with pYIN) from the POLIPHONE corpus. This way the embedding describes the device and not the speaker or the words.

![t-SNE of device embeddings](assets/tsne_devices.png)

*t-SNE of the embeddings for the 20 POLIPHONE phones, training and validation sets.*

## Repository

| Path | Content |
|---|---|
| `src/training.py` | `Trainer` class: training loop with scheduler, early stopping, gradient clipping and resumable checkpoints. |
| `src/eer_evaluation.py` | Window-level and audio-level evaluation (EER, FAR, FRR), synthetic splice generation, localization strategies (baseline, median, entropy), evaluation on AI splices and reports. |
| `src/inference.py` | Runs the pretrained model on one audio file and saves a figure with the distance curve. |
| `notebooks/AudioSplicingAuthentication.ipynb` | Full pipeline: data loading, split, unvoiced segment extraction, cross-validation, training, calibration, final evaluations, bootstrap and diagnostics. Meant to run on Google Colab. |
| `src/audiosplicingauthentication.py` | The same notebook exported as a script. |
| `notebooks/demo.ipynb` | Colab demo on an original and a spliced recording. |
| `docs/anexos/` | Appendices of the thesis report, in Spanish. |
| `weights/` | Pretrained weights (3.6 MB). |
| `assets/` | Figures used in this README. |

## Data

| Set | Use | Source |
|---|---|---|
| **POLIPHONE** (20 phones, speech, 44.1 kHz) | Training, validation and test | [Zenodo](https://doi.org/10.5281/zenodo.13903412) (CC BY 4.0) |
| **MOBIPHONE** | Unseen devices (generalization) | [liweigithub128/AudioDataset](https://github.com/liweigithub128/AudioDataset) |
| Splices and segments generated with AI | Evaluation with synthetic voice | [BasededatosAutenticaciondeAudios](https://github.com/DanielMorelos/BasededatosAutenticaciondeAudios) |

The notebook downloads the needed subsets (`original_recordings`, `ia_splicing_audio`, `ia_pure_audio`) with a sparse checkout of the data repository. The AI splices were generated with Silero VAD, Whisper and XTTS v2 (voice cloning). The generation pipeline is described in Appendix K of the report.

## Reproducing the results

Requirements: Python 3.11+. A GPU is recommended for training. Inference runs on CPU.

1. Copy `src/training.py` and `src/eer_evaluation.py` to `MyDrive/AudioAuthentication/`.
2. Open `notebooks/AudioSplicingAuthentication.ipynb` in Colab and mount Google Drive.
3. Set `output_path` and `run_name` in the configuration section.
4. Run the cells in order. Intermediate data, checkpoints, model, tables and figures are saved to Drive. The pipeline can resume if results already exist (`SKIP_IF_KFOLD_COMPLETE`, `SKIP_IF_FINAL_MODEL_EXISTS`, `RESUME_FROM_CHECKPOINT`).

Using the evaluation module directly:

```python
from eer_evaluation import evaluate_eer_complete

results = evaluate_eer_complete(
    model=model, test_audios=test_audios, device_to_label=device_to_label,
    device=device, n_audios_test=200,
    sr=44100, n_fft=2048, hop_length_fft=2048,
    win_sec=1.0, hop_sec=0.25, top_db=30,
    fixed_threshold={"window": tau_w, "audio": tau_a},  # frozen threshold
    distance_metric="euclidean",
)
```

## Configuration and results

| Parameter | Value |
|---|---|
| Sampling rate | 44.1 kHz |
| Window / hop (training) | 1 s / 1 s (no overlap) |
| Window / hop (evaluation) | 1 s / 0.25 s |
| STFT | `n_fft = 2048`, `hop = 2048`, Hann window, power on a logarithmic scale, z-score normalization per window |
| Embedding | 64 dimensions, L2 norm |
| Loss | CosFace (`m = 0.2`, `s = 30`) |
| Optimizer | AdamW (`lr = 1e-3`, `weight decay = 1e-4`) |
| Batch size | 128 (MPerClassSampler) |
| Distance metrics | Euclidean, Manhattan, Mahalanobis (Ledoit-Wolf), SNR |
| Seed | 42 |

| Result | Value |
|---|---|
| Seen devices, k-NN accuracy | 96.19 % (95 % CI 95.02 to 97.24) |
| Seen devices, pairwise EER (Euclidean) | 3.0 % (95 % CI 1.3 to 4.5) |
| Seen devices, window-level EER (Euclidean) | 19.4 % |
| Seen devices, audio-level AUC | 0.83 |
| Seen devices, audio-level EER | 26.0 % Euclidean, 23.5 % Manhattan, 27.0 % SNR, 32.0 % Mahalanobis |
| Seen devices, peak within 1 s of the real cut | 76 of 100 audios (median error 0.51 s) |
| Seen devices, above threshold and within 1 s | 51 of 100 audios |
| Unseen devices, audio-level AUC | 0.999 |
| Unseen devices, audio-level EER (own threshold) | 1.0 % Euclidean, 1.0 % Manhattan, 4.0 % Mahalanobis, 0.5 % SNR |
| Unseen devices, peak within 1 s of the real cut | 100 of 100 audios (median error 0.78 s) |
| Unseen devices, frozen threshold | no splice flagged |
| AI splices, audio-level AUC | 0.87 |
| AI splices, audio-level EER | 20.7 % Euclidean (21 to 29 % across metrics) |
| AI splices, peak within 1 s of the start of the inserted segment | 3 % of 162 audios (median error 17.6 s) |
| Parameters / cost per window | 912,576 / about 0.89 GMACs |
| Time for 75 s of audio | 5.7 s on CPU (Intel Xeon 2.0 GHz, 4 threads), 0.55 s on GPU (Tesla T4), both on Google Colab |

Thresholds are calibrated once on validation data and then frozen. "Own threshold" means the EER point computed on the evaluated set itself, so it measures separability.

Number of audios in each audio-level evaluation:
- Validation (threshold calibration) and test on seen devices: 100 authentic and 100 spliced, each.
- Unseen devices (MOBIPHONE): 100 authentic and 100 spliced.
- AI splices: 200 authentic and 162 spliced.

The pairwise EER uses 200 pairs per class. Full tables and confidence intervals are in the report.

## Scope and limitations

The output is a distance curve over time that shows where the recording changes source, and the examiner interprets it. The decision threshold is specific to each domain: on devices outside POLIPHONE the peaks still mark the cuts, but on a smaller scale, so the threshold has to be recalibrated. MOBIPHONE also differs from POLIPHONE in bandwidth, noise and voices. The model was trained only on source changes between real phones, with no synthetic audio. Even so, it detects splices made with AI-cloned voice at audio level (EER about 21 %), but it cannot locate them. Studying how voice synthesis affects the traces the model relies on was outside the scope of the project.

There are two natural next steps: a self-calibration system that adjusts the threshold from a small sample of the new domain, and training with AI splices or pairing the model with a detector of synthetic speech.

![Same model on unseen devices: each cut produces a peak on a smaller scale](assets/domain_shift.png)

*Recording with four splices between MOBIPHONE devices. Each cut produces a peak, on a smaller scale than in the training domain.*

## Thesis report

*Autenticación de Evidencia de Audio y Detección de Empalmes entre Dispositivos mediante Aprendizaje de Métricas de Distancia sobre Segmentos de Voz No Vocalizados*, Universidad Industrial de Santander (2026), in Spanish. [Repository record](https://noesis.uis.edu.co/handle/20.500.14071/48724).

## References

- Salvi, D. et al. (2024). *POLIPHONE: A dataset for smartphone model identification from audio recordings.* Zenodo.
- Kotropoulos, C., & Samaras, S. (2014). *Mobile phone identification using recorded speech signals.* IEEE DSP.
- Wang, H. et al. (2018). *CosFace: Large margin cosine loss for deep face recognition.* CVPR.
- Leonzio, D. U. et al. (2023). *Audio splicing detection and localization based on acquisition device traces.* IEEE TIFS.
- Calderón Ardila, E. F. (2023). *Enfoque de aprendizaje de distancias para la detección de cambios de micrófono en archivos de audio.* UIS.

## Authors

Daniel Jeshua Morelos Villamizar, Mariana Aleán Rincón and Carlos Julio Solano Cala. Director: Franklin Alexander Sepúlveda Sepúlveda. Escuela de Ingenierías Eléctrica, Electrónica y Telecomunicaciones (E3T), Universidad Industrial de Santander.
