# Reale Onboard-Pipeline: kompakter Performance-Bericht

**Messung:** SLURM-Job 174110, erfolgreich abgeschlossen am 28.11.2026
**Umfang:** Nur die später onboard benötigte Wahrnehmungs- und Tracking-Pipeline; **kein Gazebo, kein Rendering, keine Flugphysik**.

## Testaufbau

- Eingang: aufgezeichnetes Kameravideo, 3840×2160 bei 30 FPS; MP4-Decoding ist enthalten.
- Pipeline: Frame-Decoding → Kandidatensuche → ROI → YOLO-Preprocessing → YOLO → Postprocessing/Klassifikation → Bildtracking → 2D-/3D-Kalman → Guidance-Berechnung → JSON-Telemetrie.
- Modell: YOLO26n-P2, 2.516.504 Parameter, FP16, Ultralytics/PyTorch.
- Je Profil: 30 Warm-up-Frames und anschließend 300 gemessene Frames.

## Verwendete Hardware und maximale Nutzung

| Ressource | Messwert |
|---|---:|
| GPU | NVIDIA L40S, 46.068 MiB VRAM |
| CPU | AMD EPYC 9254; 8 logische Kerne reserviert |
| Reservierter RAM | 24 GB |
| Maximaler Job-RSS laut SLURM | ca. 2,93 GB |
| Maximaler Prozess-RSS | ca. 2,50 GB |
| Maximal verwendeter VRAM | 897 MiB |
| Höchste mittlere CPU-Nutzung | 167,5 % = ca. 1,68 CPU-Kerne im ungebremsten Durchsatztest |
| CPU bei 1920/30 FPS Echtzeit | 68,9 % = ca. 0,69 CPU-Kern im Mittel |
| GPU bei 1920/30 FPS Echtzeit | 13,9 % Mittel, 17 % P95, 18 % Maximum |
| GPU im 1920-Maximaldurchsatz | 30,5 % Mittel, 33 % Maximum |
| Gemessene GPU-Leistung | bis 160,2 W im Maximaldurchsatz; 116,9 W Maximum bei 1920/30 FPS Echtzeit |

## Ergebnisse

| YOLO-Eingang | Echtzeit-FPS | Maximaldurchsatz | Frame mean / P95 | YOLO-Inferenz mean / P95 | Deadline-Verstöße bei 30 FPS |
|---:|---:|---:|---:|---:|---:|
| 320 FP16 | 30,0 | 71,4 FPS | 12,69 / 14,62 ms | 5,45 / 5,73 ms | 0 % |
| 640 FP16 | 30,0 | 75,1 FPS | 13,56 / 15,94 ms | 5,47 / 5,74 ms | 0 % |
| 960 FP16 | 30,0 | 71,4 FPS | 13,73 / 16,22 ms | 5,61 / 5,81 ms | 0 % |
| 1920 FP16 | 30,0 | 65,6 FPS | 15,71 / 18,65 ms | 5,69 / 5,89 ms | 0 % |

1920 FP16 bei 30 YOLO-Auswertungen/s war der anspruchsvollste praxisnahe Test. Die komplette gemessene Pipeline hielt stabil 30 FPS und hatte bei P95 noch rund **14,7 ms Reserve** zum 33,33-ms-Limit. Im ungebremsten Test wurden **65,6 vollständige Pipeline-Frames/s** erreicht.

### Zeitanteile bei 1920 FP16 und 30 FPS

| Pipeline-Stufe | Mittelwert |
|---|---:|
| MP4-Decoding | 3,90 ms |
| Kandidatensuche | 0,84 ms |
| ROI | 0,91 ms |
| YOLO-Preprocessing | 1,36 ms |
| YOLO-GPU-Inferenz | 5,69 ms |
| YOLO gesamt inkl. Vor-/Nachverarbeitung | 7,91 ms |
| Kalman + Guidance | 2,05 ms |
| Tracking | 0,01 ms |
| Telemetrie | 0,02 ms |
| Gesamter Frame | 15,71 ms; P95 18,65 ms |

## Fazit für die Hardwareauswahl

- Auf der L40S erfüllt die gesamte gemessene Pipeline 30 FPS selbst mit 1920er YOLO-Eingang deutlich.
- Für das Zielgerät sind **8 GB RAM** empfehlenswert. Die Messung benötigt knapp 3 GB, aber Betriebssystem, ROS 2, Kamera-/ISP-Puffer und Autopilot-Kommunikation brauchen Reserve.
- Mindestens etwa **10–12 INT8-TOPS**, mindestens **6 moderne CPU-Kerne** und ein geeigneter Kamera-ISP/MIPI-Eingang sind als Startpunkt sinnvoll.
- Die L40S-Werte lassen sich nicht direkt auf CAM-3576Q38, Jetson oder Qualcomm übertragen. Vor der Hardwarefreigabe muss dieselbe Pipeline auf dem Zielgerät mit dessen Backend erneut gemessen werden.

## Noch nicht enthalten

- reale Kamera: Belichtung, Sensor-Readout, ISP sowie MIPI-/USB-Treiberlatenz
- ROS-2-Transport und PX4-/ArduPilot-Verbindung
- Hardware-Videoaufzeichnung
- Zielhardware-Messung mit TensorRT INT8 bzw. RKNN INT8
- echte Leistungsaufnahme und Temperatur des späteren Embedded-Rechners

Die Zahlen sind reale Messwerte des Pipeline-Replays, keine CAM-3576Q38-Projektion. Das Eingangsvideo stammt zwar aus einer früheren Simulation, während dieses Tests liefen jedoch weder Gazebo noch Rendering oder Flugphysik.
