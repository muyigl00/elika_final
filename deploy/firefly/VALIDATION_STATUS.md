# Firefly export validation status

## Erledigt

| Artefakt | Status |
|---|---|
| YOLO26n-P2 640 ONNX → RK3576 INT8 RKNN | erfolgreich, 360 Kalibrierbilder |
| YOLO26n-P2 960 ONNX → RK3576 INT8 RKNN | erfolgreich, 360 Kalibrierbilder |
| RKNN-/ONNX-/Beispielbild-Checksummen | geprüft |
| C++-RKNN-Benchmark | Syntax mit RKNN-2.x-API und OpenCV-Headern geprüft |
| Bestehende Projekt-Unit-Tests | 36/36 erfolgreich |
| Shell- und Python-Syntax | erfolgreich geprüft |

## Modellvergleich vor dem Boardtest

- 640 ist der primäre Performance-Modus.
- 960 ist der Qualitätsmodus für kleine Ziele; im vorhandenen L40S-Replay
  erkannte er das Ziel rund 6,6 Sekunden früher als 640.
- Vorhandene L40S-Performancezahlen sind keine RK3576-Messwerte.

## Auf echter CAM-3576Q38 noch zu messen

- End-to-End-FPS und P95-Latenz für 640 und 960.
- NPU-Auslastung, CPU-Auslastung, RAM und Temperatur.
- Ergebnisqualität mit realem Kamerastream.
- Dauerbetrieb und Thermal Throttling.
- MIPI/V4L2/GStreamer-Latenz der final ausgewählten Kamera.
