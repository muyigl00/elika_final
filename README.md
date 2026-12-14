# ELIKA Shahed tracker

Containerfreie Referenzimplementierung für Simulation, Replay und spätere
Kamera-Inferenz auf der Firefly CAM-3576Q38 (RK3576). Das Repository wurde aus
`shahed_detection_benchmark_native_real` exportiert; lokale Laufzeitumgebungen,
Builds, Logs, Videos und alte Ergebnisse sind bewusst nicht enthalten.

## Enthalten

- ROS 2 Jazzy / Gazebo Sim Testumgebung mit Radar-, Kamera-, Kalman- und
  Intercept-Logik.
- C++-Observer für reale ROS-Bild- und Telemetriequellen.
- YOLO26n-P2-Gewichte und ONNX-Referenzmodell (640 px).
- Vorab für RK3576 kompilierte INT8-RKNN-Modelle in 640 und 960 px.
- Eigenständiger C++-RKNN-Benchmark für die CAM-3576Q38.
- Setup-, Verifikations- und SLURM-Skripte für die x86-Entwicklung.

## Schnellstart auf Linux/x86

```bash
git clone <REPOSITORY-URL> elika
cd elika
bash scripts/setup.sh
bash scripts/verify_repository.sh
```

Die vollständige Simulation und der ROS-Observer sind in
[docs/NATIVE_PIPELINE.md](docs/NATIVE_PIPELINE.md) beschrieben.

## Schnellstart auf der Firefly CAM-3576Q38

Auf dem Board muss das Firefly-Linux-Image mit funktionierendem NPU-Treiber
installiert sein. Danach:

```bash
cd elika
bash deploy/firefly/scripts/verify_board.sh
bash deploy/firefly/scripts/build_on_board.sh
bash deploy/firefly/scripts/run_benchmark.sh 640
```

Details, Voraussetzungen und der 960-px-Aufruf stehen in
[deploy/firefly/README.md](deploy/firefly/README.md).

## Wichtiger Status

Die RKNN-Dateien wurden mit RKNN Toolkit2 2.5.0 für `rk3576` erfolgreich
erzeugt. Die gemessenen L40S-Werte im Projekt sind keine Firefly-Messwerte.
FPS, Temperatur, RAM und NPU-Auslastung müssen auf dem physischen Board noch
gemessen werden. Die direkte Anbindung einer konkreten MIPI-Kamera an den
ROS-Observer hängt außerdem vom gewählten Firefly-Kameratreiber und dessen
GStreamer/V4L2-Pipeline ab.

Vor einer öffentlichen Veröffentlichung bitte
[GITHUB_UPLOAD_CHECKLIST.md](GITHUB_UPLOAD_CHECKLIST.md) und
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) prüfen.
