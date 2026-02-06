# edf_parser_and_analyser 🧠

## 👋 About Me & The Project

Hi! I'm a **2nd-year Biomedical Engineering student**. I created this project to improve my coding skills and deepen my understanding of biomedical signal processing. 

This repository contains a Python library I built from scratch to analyze **EDF (European Data Format)** files, which are commonly used for EEG recordings. It includes tools for parsing raw data, applying signal processing techniques, and even a basic algorithm to detect eye blinks!

> **Note:** This is a learning project. While I've tried my best to ensure accuracy, there might be some bugs or edge cases I haven't caught yet. Feedback is always welcome!

## 🚀 Features

*   **EDF Parsing:** Reads headers and signal data directly from EDF files (converts digital values to physical units like µV).
*   **Signal Processing:**
    *   **Bandpass Filtering:** Butterworth filters to isolate specific frequency bands (e.g., Alpha, Beta waves).
    *   **Fourier Transform (FFT):** To analyze frequency components.
    *   **Hilbert Transform:** To extract the analytic signal and amplitude envelope.
*   **Blink Detection:** An algorithm that analyzes FP1/FP2 channels to detect eye blinks based on amplitude and duration thresholds, with artifact rejection using Occipital channels.
*   **Visualization:** Integration with `matplotlib` to plot signals and transforms.

## 🛠️ Installation

1.  Clone this repository:
    ```bash
    git clone https://github.com/yourusername/edf_parser_and_analyser.git
    cd edf_parser_and_analyser
    ```

2.  Install the required libraries:
    ```bash
    pip install numpy scipy matplotlib
    ```

## 📖 How to Use

### 1. Using the Library
You can import `EDFlib` in your own scripts:

```python
from EDFlib import EDFlib
import matplotlib.pyplot as plt

# Load an EDF file
data = EDFlib.RawData("path/to/your/file.edf")
data.parse_header()
data.read_data()
data.convert_to_matrix()
data.convert_digital_to_physical()

# Apply a Bandpass Filter (e.g., Alpha band 8-12 Hz)
data.apply_bandpass_filter("EEG O1", low_cut=8, high_cut=12)

# Plot the result (using your own plotting code or upcoming features)
plt.plot(data.filtered_signals["EEG O1"])
plt.show()
```

### 2. Running a Test
I've included a `test.py` script to demonstrate the functionality:

```bash
python EDFlib/test.py
```

### 3. Blink Detection
To use the blink detector:

```python
from edf_analyser.edf_analyser import BlinkDetector

detector = BlinkDetector("path/to/file.edf")
blinks = detector.detect_blinks()
print(f"Detected blinks at (seconds): {blinks}")
```

## 📂 Project Structure

*   `EDFlib/`
    *   `EDFlib.py`: The core class `RawData` for handling EDF files.
*   `edf_analyser/`
    *   `edf_analyser.py`: Contains the `BlinkDetector` class.
*   `sample/`: Inside EDFlib folder - place your sample EDF files here.

## 📚 What I Learned
Working on this project helped me understand:
*   How binary files are structured (EDF header/data records).
*   The math behind FFT and Hilbert transforms.
*   How to implement digital filters in Python using `scipy`.
*   Structuring a Python project with multiple modules.

---

