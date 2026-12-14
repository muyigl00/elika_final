# Firefly CAM-3576Q38 deployment

Dieser Ordner ist der schlanke Zielpfad für das RK3576-Board. Er benötigt auf
dem Board kein PyTorch, Ultralytics, ROS oder Python für die Inferenz.

## Voraussetzungen auf dem Board

- Firefly Linux/Ubuntu für CAM-3576Q38 mit funktionierendem RKNN-NPU-Treiber.
- AArch64 C++-Compiler, CMake, pkg-config und OpenCV-Entwicklungsdateien.
- RKNN Runtime C API (`rknn_api.h` und `librknnrt.so`). Viele Firefly-Images
  liefern die Runtime bereits mit; andernfalls kann das Build-Skript das
  offizielle RKNN-Toolkit2-Repository lokal auschecken.
- Für reale Kameraeingabe zusätzlich der passende Firefly-MIPI-Treiber bzw.
  eine funktionierende V4L2/GStreamer-Quelle. Der enthaltene Benchmark nutzt
  absichtlich zuerst ein Bild, um NPU und Modell isoliert zu validieren.

## Board prüfen und bauen

```bash
bash deploy/firefly/scripts/verify_board.sh
bash deploy/firefly/scripts/build_on_board.sh
```

Optional kann ein vorhandenes RKNN-SDK explizit angegeben werden:

```bash
RKNN_SDK_ROOT=/pfad/zu/rknn-toolkit2 \
  bash deploy/firefly/scripts/build_on_board.sh
```

## Benchmarks

```bash
bash deploy/firefly/scripts/run_benchmark.sh 640
bash deploy/firefly/scripts/run_benchmark.sh 960
```

Die Ausgabe enthält Preprocessing-, NPU- und End-to-End-Zeiten sowie
Detektionszahl und beste Shahed-Confidence. 640 ist der Performance-Startpunkt;
960 ist die Qualitätsvariante für kleine, weit entfernte Objekte.

## Modellkonvertierung auf x86 Ubuntu

RKNN Toolkit2 läuft zur Modellkonvertierung auf x86 Linux, nicht auf dem Board.
Die fertigen `.rknn`-Dateien werden anschließend auf das Board kopiert.

```bash
cd deploy/firefly/conversion
bash setup_conversion.sh
source .venv/bin/activate
python make_dataset.py --images /pfad/zu/kalibrierbildern --output data/dataset.txt
python convert_rknn.py \
  --onnx shahed_yolo26n_p2_640.onnx \
  --dataset data/dataset.txt \
  --output ../models/shahed_yolo26n_p2_640_int8.rknn
```

Mindestens 100 repräsentative Kalibrierbilder sind erforderlich. Die aktuell
beigelegten RKNN-Modelle wurden mit 360 Bildern erzeugt.

## Noch offen

- FPS, RAM, Temperatur und Drosselung auf einer echten CAM-3576Q38 messen.
- Kamera-Adapter für das konkrete MIPI-Modul und dessen Zoomsteuerung ergänzen.
- RKNN-Backend in den ROS-2-Live-Observer integrieren; aktuell ist der
  eigenständige Board-Benchmark RKNN-basiert, der ROS-Observer nutzt ONNX über
  OpenCV-DNN.
