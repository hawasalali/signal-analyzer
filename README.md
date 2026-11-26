# signal-analyzer

# Real-Time Data & Signal Analyzer (NumPy + Tkinter)

Ein desktopbasierter Signal-Analyzer in Python mit **NumPy**, **Matplotlib** und **Tkinter**.  
Berechnungen laufen im Hintergrund-Thread, damit die Benutzeroberfläche auch bei 1.000.000 Datenpunkten flüssig bleibt.

## Features
- Generierung eines verrauschten Testsignals mit **1.000.000 Datenpunkten**
- Gleitender Mittelwert (Moving Average) mit Edge-Padding zur Rauschreduktion
- Optionales Downsampling (`::step`) für schnelles Rendern im Plot
- Normalisierung auf `[0..1]` sowie Ein-/Ausblenden des Rohsignals
- Live-Statistiken (`Total points`, `Plotted`, `Mean`, `Std`, `Min`, `Max`)
- Import/Export von `.npz`-Archiven und Laden eigener `.csv`-Dateien

## Installation & Start

```bash
pip install -r requirements.txt
python signal_analyzer.py