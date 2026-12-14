# INT8-Onboard-Pipeline: Performance-Bericht

**Messung:** SLURM-Job 177413, erfolgreich abgeschlossen am 30.11.2026
**Scope:** 4K-Eingang → Decoding → Kandidatensuche → ROI → TensorRT-INT8-YOLO → Postprocessing → Tracking → 2D-/3D-Kalman → Guidance → Telemetrie. **Kein Gazebo, kein Rendering, keine Flugphysik und kein Video-Encoding.**

## Testaufbau

- Eingang: reproduzierbares 3840×2160/30-FPS-MP4 statt einer physischen Kamera.
- Modell: YOLO26n-P2, 2.516.504 Parameter, statische TensorRT-INT8-Engines.
- Größen: 640×640, 960×960 und 1920×1920.
- Pro Größe und Modus: 30 Warm-up-Frames, danach 600 gemessene Frames.
- Modi: auf 30 FPS begrenzte Echtzeit und ungebremster Maximaldurchsatz.

## Hardware und maximale Nutzung

| Ressource | Messwert |
|---|---:|
| GPU | NVIDIA L40S, 46.068 MiB VRAM |
| CPU | AMD EPYC 9254; 8 logische Kerne reserviert |
| Reservierter RAM | 24 GB |
| Maximaler Job-RSS laut SLURM | ca. 2,34 GiB |
| Maximaler Prozess-RSS | 2.044 MiB |
| Maximal verwendeter VRAM | 1.339 MiB |
| Höchste mittlere CPU-Nutzung | 240,3 % = ca. 2,40 CPU-Kerne im Maximaldurchsatz |
| Höchste Echtzeit-CPU-Nutzung | 62,3 % = ca. 0,62 CPU-Kern im Mittel |
| Höchste GPU-Auslastung | 33 % im Maximaldurchsatz; 11 % bei 30 FPS |
| Höchste gemessene GPU-Leistung | 137,9 W im Maximaldurchsatz; 118,0 W bei 30 FPS |
| Höchste GPU-Temperatur | 46,2 °C |

## INT8-Ergebnisse

### Vollständige Pipeline bei 30 FPS

| INT8-Größe | Erreichte FPS | Frame mean / P95 | TRT-Inferenz mean / P95 | YOLO gesamt mean / P95 | CPU | GPU mean / max | VRAM | 30-FPS-Verstöße |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 29,94 | 9,55 / 12,01 ms | 1,42 / 1,49 ms | 2,62 / 3,02 ms | 56,4 % | 3,0 / 4 % | 609 MiB | 0 % |
| 960 | 29,95 | 7,63 / 10,26 ms | 1,45 / 1,55 ms | 2,66 / 3,07 ms | 53,7 % | 4,0 / 5 % | 729 MiB | 0 % |
| 1920 | 29,97 | 10,23 / 12,40 ms | 2,51 / 2,52 ms | 4,73 / 5,06 ms | 62,3 % | 9,0 / 11 % | 1.339 MiB | 0 % |

Alle drei Profile erreichen 30 FPS ohne Deadline-Verstoß. Selbst 1920 INT8 benötigt bei P95 nur 12,40 ms für die gemessene Gesamtpipeline und lässt damit rund **20,9 ms Rechenreserve** zum 33,33-ms-Limit auf der L40S.

### Ungebremster Maximaldurchsatz

| INT8-Größe | Pipeline-FPS | Frame mean / P95 | TRT-Inferenz mean / P95 | Mittlere CPU-Kerne | GPU mean / max |
|---:|---:|---:|---:|---:|---:|
| 640 | 128,8 | 7,70 / 8,82 ms | 1,30 / 1,42 ms | 2,19 | 13,7 / 17 % |
| 960 | 135,3 | 7,34 / 9,40 ms | 1,28 / 1,40 ms | 2,40 | 17,6 / 19 % |
| 1920 | 100,2 | 9,93 / 11,81 ms | 2,49 / 2,51 ms | 2,07 | 29,9 / 33 % |

Die leicht höhere Gesamt-FPS bei 960 gegenüber 640 stammt aus Schwankungen der CPU-Stufen wie MP4-Decoding und Kalman; die eigentliche 960er Inferenz ist erwartungsgemäß nicht schneller als 640.

## Pipeline-Anteile bei 1920 INT8 / 30 FPS

| Stufe | Mittelwert |
|---|---:|
| MP4-Decoding | 2,44 ms |
| Kandidatensuche | 0,50 ms |
| ROI | 0,84 ms |
| YOLO-Preprocessing | 1,34 ms |
| TensorRT-INT8-Inferenz | 2,51 ms |
| YOLO-Postprocessing | 0,60 ms |
| YOLO gesamt | 4,73 ms |
| Tracking | ca. 0,01 ms |
| Kalman + Guidance | 1,63 ms |
| Gesamter Frame | 10,23 ms; P95 12,40 ms |

## Ergebnis für die Hardwareentscheidung

- Der L40S-Test beweist, dass die vollständige gemessene Pipeline mit allen drei INT8-Größen 30 FPS erreicht.
- **960 INT8** ist aktuell der sinnvollste Startpunkt für Embedded-Hardware: fast gleicher Speicherbedarf wie 640, deutlich weniger Last als 1920 und bessere Kleinzielreserve als 640.
- Für das Zielsystem bleiben **8 GB RAM** empfehlenswert. Die Pipeline selbst lag bei ungefähr 2,0–2,34 GiB, zusätzlich werden RAM für Linux, ROS 2, Kamera/ISP, Autopilot-Link und Sicherheitsprozesse benötigt.
- Die L40S-Ergebnisse beweisen **nicht**, dass CAM-3576Q38 dieselben FPS erreicht. Dafür müssen die Engines nach RKNN INT8 konvertiert und genau dieser Benchmark auf dem RK3576 ausgeführt werden.

## Grenzen der Messung

- Keine physische Kamera: Sensor, Belichtung, ISP, MIPI/USB und Treiberlatenz fehlen.
- ROS 2 und PX4/ArduPilot-Kommunikation fehlen noch.
- TensorRT-Engines sind L40S-spezifisch und nicht auf dem CAM-3576Q38 verwendbar.
- Der Benchmark nutzt aktuell Python/Ultralytics als Orchestrierung; die finale C++-Pipeline ist separat auf Zielhardware zu messen.
- Detection-Hits aus diesem einen Replay sind kein mAP-/Qualitätsbenchmark.

Rohdaten: `results/int8_pipeline_performance_177413/{640,960,1920}_int8/result.json`
