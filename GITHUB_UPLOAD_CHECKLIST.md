# GitHub upload checklist

## Bereits erledigt

- Lokale Umgebungen, Builds, Caches, Logs, Videos und Ergebnisse ausgeschlossen.
- Keine TensorRT-Engine oder sonstige hardwaregebundene x86-Runtime übernommen.
- RK3576-Modelle, ONNX-Quellen und Modellmetadaten mit SHA-256 dokumentiert.
- Shell- und Python-Syntax sowie Repository-Struktur lokal prüfbar.
- Einzeldateien bleiben unter dem GitHub-Limit von 100 MB.

## Vor einem öffentlichen Push prüfen

1. Eigentums- und Weitergaberecht der trainierten Gewichte bestätigen.
2. Attribution der verwendeten Datensätze, Meshes und Drittsoftware bestätigen.
3. Gewünschte Projektlizenz auswählen; absichtlich wurde keine Lizenz erfunden.
4. Repository noch einmal auf Zugangsdaten und interne Namen prüfen.
5. Firefly-Modell auf echter CAM-3576Q38 ausführen und Messbericht ergänzen.

## Push

```bash
git remote add origin https://github.com/<ORG>/<REPO>.git
git push --set-upstream origin main
```
