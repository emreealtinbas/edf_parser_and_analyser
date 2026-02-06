
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

class RawData:
    """
    A class to parse, process, and visualize EEG data from EDF (European Data Format) files.
    """

    def __init__(self, file_path):
        """
        Initializes the RawData object with the path to the EDF file.
        """
        self.file_path = file_path

    def parse_header(self): 
        """
        Reads the fixed-length and variable-length header information from the EDF file.
        Extracts patient info, recording metadata, and channel-specific parameters.
        """
        with open(self.file_path, "rb") as f:
            self.version = f.read(8).decode("ascii").strip()
            self.patient_id = f.read(80).decode("ascii").strip()
            self.recording_id = f.read(80).decode("ascii").strip()
            self.start_date = f.read(8).decode("ascii").strip()
            self.start_time = f.read(8).decode("ascii").strip()
            self.header_size = (f.read(8).decode("ascii").strip())
            self.header_size_int = int(self.header_size)
            self.reserved_area = f.read(44).decode("ascii").strip()

            self.ndr = f.read(8).decode("ascii").strip() # ndr: Number of Data Records
            self.ndr_int = int(self.ndr)

            self.ddr = f.read(8).decode("ascii").strip() # ddr: Duration of a Data Record
            self.ddr_int = float(self.ddr)

            self.nc = f.read(4).decode("ascii").strip() # nc: Number of Channels
            self.nc_int = int(self.nc)

            self.labels = []
            self.transcuder_type = []
            self.physical_dimension = []
            self.physical_min = []
            self.physical_max = []
            self.digital_min = []
            self.digital_max = []
            self.prefiltering = []
            self.ns = [] # ns: Number of Samples
    
            for i in range(self.nc_int):
                self.labels.append(f.read(16).decode("ascii").strip())

            for i in range(self.nc_int):
                self.transcuder_type.append(f.read(80).decode("ascii").strip())

            for i in range(self.nc_int):
                self.physical_dimension.append(f.read(8).decode("ascii").strip())

            for i in range(self.nc_int):
                self.physical_min.append(float(f.read(8).decode("ascii").strip()))

            for i in range(self.nc_int):
                self.physical_max.append(float(f.read(8).decode("ascii").strip()))

            for i in range(self.nc_int):
                self.digital_min.append(int(f.read(8).decode("ascii").strip()))

            for i in range(self.nc_int):
                self.digital_max.append(int(f.read(8).decode("ascii").strip()))

            for i in range(self.nc_int):
                self.prefiltering.append(f.read(80).decode("ascii").strip())

            for i in range(self.nc_int):
                self.ns.append(int(f.read(8).decode("ascii").strip()))

            f.read(32*self.nc_int) # Skip 32 bytes for each channel (reserved area)
    
    def read_data(self): 
        """
        Reads the raw binary signal data from the EDF file and converts it into 
        a NumPy array of 16-bit integers.
        
        WARNING: This method loads the entire EDF data section into RAM.
        For very large files (e.g., multi-hour recordings with many channels),
        this may cause memory issues. Consider implementing chunked reading
        for production use with large files.
        """
        with open(self.file_path, "rb") as f:
            f.seek(self.header_size_int)
            self.raw_eeg_bytes = f.read()

        self.raw_eeg_data = np.frombuffer(self.raw_eeg_bytes, dtype="<i2")

        assert sum(self.ns) * self.ndr_int == len(self.raw_eeg_data), "Data size mismatch"

    def convert_to_matrix(self): 
        """
        Reshapes the raw signal data into a matrix and maps each channel's 
        data to its corresponding label in a dictionary.
        """
        self.raw_eeg_data_reshaped = self.raw_eeg_data.reshape(self.ndr_int, sum(self.ns))

        self.raw_eeg_data_reshaped_dictionary = {}

        offset = 0
        for i in range(self.nc_int):
            current_channel_ns = self.ns[i]
            sliced_matris = self.raw_eeg_data_reshaped[:, offset:offset + current_channel_ns]
            sliced_matris_flattened = sliced_matris.flatten()
            self.raw_eeg_data_reshaped_dictionary[self.labels[i]] = sliced_matris_flattened
            offset = offset + current_channel_ns

    def convert_digital_to_physical(self): 
        """
        Converts the raw digital values into physical units (e.g., microvolts) 
        using the gains calculated from header information.
        """
        self.physical_signals = {}

        for i in range(self.nc_int):
            physical_min = self.physical_min[i]
            physical_max = self.physical_max[i]
            digital_min = self.digital_min[i]
            digital_max = self.digital_max[i]

            if digital_max == digital_min:
                gain = 0
            else:
                gain = (physical_max - physical_min) / (digital_max - digital_min)

            channel_values = self.raw_eeg_data_reshaped_dictionary[self.labels[i]]
            channel_values = channel_values.astype(np.float64)

            physical_values = (channel_values - digital_min) * gain + physical_min

            self.physical_signals[self.labels[i]] = physical_values

    def _filter_single_channel(self, channel_name, low_cut, high_cut, order):
        """
        Internal helper to apply bandpass filter to a single channel.
        Returns the filtered data array.
        
        Automatically clamps filter frequencies to valid Nyquist range.
        """
        raw_data = self.physical_signals[channel_name]
        idx = self.labels.index(channel_name)
        fs = self.ns[idx] / self.ddr_int
        nyquist = 0.5 * fs
        
        # Clamp frequencies to valid Nyquist range (0 < Wn < 1)
        # High cutoff must be less than Nyquist frequency
        effective_high = min(high_cut, nyquist * 0.99)
        # Low cutoff must be greater than 0
        effective_low = max(low_cut, 0.01)
        
        # If frequencies are invalid after clamping, return unfiltered data
        if effective_low >= effective_high:
            print(f"Warning: Cannot filter '{channel_name}' - frequency range invalid (fs={fs:.1f} Hz)")
            return raw_data
        
        low = effective_low / nyquist
        high = effective_high / nyquist
        
        b, a = signal.butter(order, [low, high], btype='band')
        return signal.filtfilt(b, a, raw_data)

    def apply_bandpass_filter(self, channel_name, low_cut=0.5, high_cut=40.0, order=4):
        """
        Applies a Butterworth bandpass filter to a specific channel or all channels.
        Useful for removing noise outside the relevant frequency bands (e.g., 0.5-40 Hz).
        
        Args:
            channel_name: Channel label string, or "all" to filter all channels.
            low_cut: Low frequency cutoff in Hz (default: 0.5).
            high_cut: High frequency cutoff in Hz (default: 40.0).
            order: Filter order (default: 4).
        
        Sets:
            self.filtered_data: Filtered data for single channel or last processed channel.
            self.filtered_signals: Dictionary of all filtered channels (when channel_name="all").
        """
        # Initialize the filtered signals dictionary
        if not hasattr(self, 'filtered_signals'):
            self.filtered_signals = {}
        
        if channel_name == "all":
            for ch in self.labels:
                filtered = self._filter_single_channel(ch, low_cut, high_cut, order)
                self.filtered_signals[ch] = filtered
                self.filtered_data = filtered  # Keep last one for backward compatibility
                print(f'Channel "{ch}" filtered: {low_cut}-{high_cut} Hz (Butterworth Order {order})')
        else:
            filtered = self._filter_single_channel(channel_name, low_cut, high_cut, order)
            self.filtered_signals[channel_name] = filtered
            self.filtered_data = filtered


    def fourier_transform(self, channel_name, use_filtered=False):
        """
        Computes the Fast Fourier Transform (FFT) of a channel's signal data.
        
        Args:
            channel_name: Channel label string.
            use_filtered: If True, uses filtered_data; otherwise uses physical_signals.
        
        Returns:
            tuple: (freq_axis, fourier_amplitudes) - frequency axis (Hz) and amplitude values.
        """
        if use_filtered and hasattr(self, 'filtered_signals') and channel_name in self.filtered_signals:
            signal_data = self.filtered_signals[channel_name].copy()
        else:
            signal_data = self.physical_signals[channel_name].copy()
        
        # Get sampling rate for this channel
        idx = self.labels.index(channel_name)
        sampling_rate = self.ns[idx] / self.ddr_int
        
        # Compute FFT
        n = len(signal_data)
        signal_data = signal_data - np.mean(signal_data)  # Remove DC component
        
        fourier = np.fft.fft(signal_data)
        fourier_abs = np.abs(fourier)[:n // 2]
        fourier_normalized = fourier_abs / n
        fourier_amplitudes = fourier_normalized * 2
        
        timestep = 1 / sampling_rate
        freq_axis = np.fft.fftfreq(n, d=timestep)[:n // 2]
        
        return freq_axis, fourier_amplitudes

    def hilbert_transform(self, channel_name, low_cut=0.5, high_cut=40.0):
        """
        Applies a bandpass filter to the specified channel signal, then computes the analytic signal using Hilbert Transform.
        Plots the filtered signal and the amplitude envelope.
        """
        self.apply_bandpass_filter(channel_name, low_cut, high_cut)
        data_of_this_channel = self.filtered_data
        
        analytic_signal = signal.hilbert(data_of_this_channel)
        amplitude_envelope = np.abs(analytic_signal)
        
        number_of_this_channel = self.labels.index(channel_name)
        ns_of_this_channel = self.ns[number_of_this_channel]
        ddr_of_this_channel = self.ddr_int
        frequency_of_channel = ns_of_this_channel / ddr_of_this_channel
        
        number_of_points = len(data_of_this_channel)
        total_time = number_of_points / frequency_of_channel
        time_axis = np.linspace(0, total_time, number_of_points, endpoint=True)
        
        # Store results as instance attributes
        self.hilbert_time_axis = time_axis
        self.hilbert_filtered_signal = data_of_this_channel
        self.hilbert_amplitude_envelope = amplitude_envelope
        self.hilbert_analytic_signal = analytic_signal

if __name__ == "__main__":
    # Example usage:
    # read_edf_data = RawData("sample/your_file.edf")
    # ... (other methods)
    pass
