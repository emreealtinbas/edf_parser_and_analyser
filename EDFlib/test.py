import os
import sys

# Ensure we can import EDFlib from the current directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import EDFlib
import matplotlib.pyplot as plt


file_path = os.path.join(os.path.dirname(__file__), "sample", "ma0844az_1-1+.edf")
veri = EDFlib.RawData(file_path)


veri.parse_header()
print(veri.labels)
veri.read_data()
veri.convert_to_matrix()
veri.convert_digital_to_physical()

# Hilbert Transform - stores results in instance attributes
veri.hilbert_transform("EEG C3", 8, 30)

# Plot Hilbert Transform results
plt.figure(figsize=(12, 4))
plt.plot(veri.hilbert_time_axis, veri.hilbert_filtered_signal, label="Filtered Signal", alpha=0.7)
plt.plot(veri.hilbert_time_axis, veri.hilbert_amplitude_envelope, label="Amplitude Envelope", color="red")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude (uV)")
plt.title("Hilbert Transform - EEG C3")
plt.legend()

# Fourier Transform - returns frequency and amplitude arrays
freq, amps = veri.fourier_transform("EEG C3")

# Plot Fourier Transform results
plt.figure(figsize=(12, 4))
plt.plot(freq, amps)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.title("Fourier Transform - EEG C3")
plt.xlim(0, 50)  # Limit to 0-50 Hz for better visualization

plt.show()


