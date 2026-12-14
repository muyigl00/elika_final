# Projektstand – Shahed Tracker (Kurzbericht)

**Stand:** 30.11.2026 · **Projekt:** `elika`

## Ziel und aktueller Aufbau

Das Projekt simuliert einen aktiven Abfangvorgang mit ROS 2/Gazebo: Radar erfasst eine Shahed im 7-km-Radius, ein 3D-Kalman-Filter schätzt Flugbahn und Kreuzungspunkt, danach übernimmt die Kamera dauerhaft. Die Verfolgerdrohne navigiert ab der Übergabe ausschließlich über Kameradaten (kein versteckter Radar-Fallback): Kandidatensuche, Lucas-Kanade-Optical-Flow, Bild-Kalman, LOS-Raten und Proportional Navigation. YOLO26n-P2 (~2,52 Mio. Parameter, P2-Head für kleine Ziele) liefert anschließend semantische Erkennung und Bounding Box. Physischer Kontakt wird über Gazebo-Kontaktsensor plus Continuous-Collision-Sweep gegen Tunnelling geprüft.

**Simulationsprofil:** Ziel ca. 300 km/h mit sanften, zeitlich begrenzten Geschwindigkeits-, Seiten- und Höhenänderungen; Verfolger maximal 400 km/h. Kamera 1920×1200 bei 30 FPS, 15° horizontalem FOV, Global-Shutter-/AR0234-Teleprofil. Abbruch bei Kontakt, Timeout, Verlassen des Radarradius oder bestätigtem Fehlanflug.

## Wesentliche Änderungen und Ergänzungen

- Kameraübergabe standardmäßig ab einem bestätigten Kandidaten mit **mindestens 10 px² über 5 Frames**; die Übergabe ist verriegelt und fällt nicht mehr auf Radar zurück.
- Kamera-Navigation vollständig auf Bildmessungen umgestellt; Optical Flow wird vorwärts/rückwärts validiert und durch einen Bild-Kalman geglättet. YOLO läuft langsamer, Optical Flow überbrückt die Zwischenframes.
- Radarführung vor Übergabe stabilisiert: geglättete 3D-Zustandsschätzung und Vorhersage des Kreuzungspunkts statt direkter Zielverfolgung.
- Realistischere Zielmanöver, Miss-Abbruch nach 15 Frames mit wieder wachsendem Abstand sowie getrennte geometrische und physikalische Kontaktprüfung ergänzt.
- Preprocessing optimiert: begrenzte ROI-Verarbeitung, reduzierte Akquisitionsrate in Benchmarks, OpenCV-GRANA-Komponentenfilter und steuerbare Threadzahl. Der frühere Engpass von etwa 50–60 ms sank im Pipeline-Benchmark auf **0,84 ms**; im vollständigen Simulationslauf benötigt die aktuelle Kandidatensuche im Mittel **4,38 ms**.
- Debugging erweitert: `frames.jsonl` mit Frame-Timings/Telemetrie, `phase_manifest.json`, Event-Screenshots und getrennte Kamera-/Top-down-Videos für `standby`, `radar_guidance`, `camera_candidate`, `camera_yolo` und `camera_confirmed`. Zusätzlich existieren Gesamtvideos mit farbcodierten Flugphasen.
- CAM-3576Q38-Sizing-Skripte und Reports hinzugefügt; Test-Suite aktualisiert (**36/36 Tests erfolgreich**).

## Validierter Referenzlauf

SLURM-Job `174109`, Ausgabe `recordings/debug_phases_10px_perf`: Kameraübergabe bei 27,0 s / 3339,9 m, erste YOLO-Erkennung bei 43,0 s / 416,6 m, bestätigtes Tracking bei 43,2 s / 378,4 m, physischer Kontakt bei 45,23 s / 1,37 m. Insgesamt 1358 Frames; sämtliche 12 Phasen-/Gesamtvideos wurden geprüft. Die Debug-Aufzeichnung erreichte 12,9 FPS bzw. RTF 0,43, da Rendering, Annotation und mehrere gleichzeitige Videoencoder bewusst mitgemessen wurden; dies ist nicht die reine Flugpipeline.

Kandidatenschwellen: 1 px² verfehlte das Ziel (118 m), 4/10/25/50 px² führten zum Kontakt (1,17–1,50 m), 100 px² übergab zu spät bzw. gar nicht. Daher bleibt **10 px² + 5 stabile Frames** der Standard.

## Reine Pipeline-Performance ohne Gazebo

Gemessen am **28.11.2026 von 15:48:55 bis 15:50:29 UTC** als SLURM-Job `174110` auf Cluster-Node `gpu130` (NVIDIA L40S, 8 zugewiesene CPU-Kerne). Als reproduzierbarer Kameraersatz wurden jeweils 300 Frames eines zuvor in Gazebo erzeugten 4K-Videos mit 30 FPS abgespielt. MP4-Decodierung und die echte Wahrnehmungs-/Tracking-Pipeline liefen dabei real; Gazebo, Kamerahardware, Sensor-/ISP-Treiber und Flugphysik waren nicht aktiv. Alle auf 30 FPS getakteten Replay-Profile blieben ohne Deadline-Verlust.

| YOLO-Eingabe | Pipeline Ø / P95 | Max. Durchsatz | Treffer | GPU / VRAM |
|---|---:|---:|---:|---:|
| 320 | 12,69 / 14,62 ms | 71,4 FPS | 22/300 | 4,7 % / 615 MiB |
| 640 | 13,56 / 15,94 ms | 75,1 FPS | 119/300 | 5,5 % / 669 MiB |
| 960 | 13,73 / 16,22 ms | 71,4 FPS | 97/300 | 6,7 % / 709 MiB |
| 1920, YOLO 30 Hz | 15,71 / 18,65 ms | 65,6 FPS | 110/300 | 13,9 % / 897 MiB |

Prozess-RSS ca. 2,5 GiB, SLURM-MaxRSS ca. 2,93 GiB. Bei 1920 lag die reine Modellinferenz im Mittel bei 5,69 ms. Ein einmaliger CUDA-/Modell-Kaltstart wurde beobachtet; für reale Runs ist Warm-up erforderlich.

## Abschätzung CAM-3576Q38 (RK3576, 6-TOPS-NPU)

Der Cluster kann die RKNN-NPU nicht emulieren; folgende Werte kombinieren einen auf 4 Compute-Threads/8 GB begrenzten CPU-Test mit einer ausdrücklich analytischen INT8-NPU-Projektion:

| Modus | Nominal asynchron | Konservativ | Bewertung |
|---|---:|---:|---|
| 640 INT8 | 53,5 FPS | 33,3 FPS | **empfohlener 30-FPS-Standard** |
| 960 INT8 | 44,1 FPS | 26,8 FPS | Qualitätsmodus, auf Hardware prüfen |
| 1920 INT8 | 17,9 FPS | 10,6 FPS | nur langsame Suche/ROI, nicht 30 FPS |

Empfehlung: **CAM-3576Q38 mit 8 GB**, 640×640 INT8 als robuster Ausgangspunkt; 960 nur nach asynchroner Kandidatenverarbeitung und Messung am echten Board. 1920 nicht als kontinuierliche 30-FPS-Inferenz einplanen.

## Artefakte und offene Punkte

Messberichte liegen unter `results/pipeline_performance_174110/` und `results/cam3576_projection_174115/`; der vollständige Debug-Run unter `recordings/debug_phases_10px_perf/`. Noch offen sind ONNX→RKNN-INT8-Konvertierung samt Kalibrierung/Genauigkeitsvergleich, die projizierte asynchrone Akquisitionsarchitektur, Tests mit realer MIPI-/ISP-Kamera sowie Messungen von FPS, Leistungsaufnahme, Temperatur und Drosselung direkt auf dem CAM-Board. Die aktuelle Referenzimplementierung nutzt weiterhin Python/PyTorch/Ultralytics; eine schlanke C++-/RKNN-Deployment-Pipeline ist noch zu erstellen.
