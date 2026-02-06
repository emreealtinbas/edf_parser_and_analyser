import sys
import os
import numpy as np

# Add the parent directory to sys.path to import EDFlib
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import EDFlib.EDFlib as EDFlib

class BlinkDetector:
    def __init__(self, file_path):
        self.file_path = file_path
        self.edf_data = EDFlib.RawData(file_path)
        self.edf_data.parse_header()
        self.edf_data.read_data()
        self.edf_data.convert_to_matrix()
        self.edf_data.convert_digital_to_physical()
        print(f"Loaded EDF file: {file_path}")
        print(f"Available channels: {self.edf_data.labels}")

    def detect_blinks(self):
        # Ayarlanabilir Sabitler
        AMPLITUDE_THRESHOLD = 150  # µV (Göz kırpma genliği)
        ARTIFACT_THRESHOLD = 150   # µV (Oksipital gürültü limiti)
        MIN_DURATION = 0.1         # Saniye (En az bu kadar süre eşik üstünde kalmalı)
        MAX_DURATION = 0.5         # Saniye (Göz kırpma genelde 400ms'den uzun sürmez)
        
        # Kanalları Bul (case-insensitive)
        fp_channels = [label for label in self.edf_data.labels if "FP1" in label.upper() or "FP2" in label.upper()]
        o_channels = [label for label in self.edf_data.labels if "O1" in label.upper() or "O2" in label.upper()]
        
        if not fp_channels:
            print("Hata: FP1 veya FP2 kanalları bulunamadı.")
            return []

        print(f"Göz kırpma analizi yapılan kanallar: {fp_channels}")
        
        candidates = []

        for fp_chan in fp_channels:
            # Sinyali ve örnekleme frekansını (fs) al
            signal = self.edf_data.physical_signals[fp_chan]
            chan_idx = self.edf_data.labels.index(fp_chan)
            ns = self.edf_data.ns[chan_idx]
            fs = ns / self.edf_data.ddr_int
            
            # ADIM 1: Mutlak değer kontrolü (Negatif göz kırpmalarını da yakalar)
            # Threshold'u geçen indexleri bul
            abs_signal = np.abs(signal)
            indices = np.where(abs_signal > AMPLITUDE_THRESHOLD)[0]
            
            if len(indices) == 0:
                continue

            # ADIM 2: Indexleri gruplara (olaylara) ayır
            # Ardışık indexleri birleştirir. Arada kopukluk varsa yeni grup yapar.
            diffs = np.diff(indices)
            splits = np.where(diffs > 1)[0] + 1
            events = np.split(indices, splits)

            for event in events:
                if len(event) == 0: continue
                
                # ADIM 3: Süre (Duration) Kontrolü
                # Olayın ne kadar sürdüğünü hesapla
                duration = len(event) / fs
                
                # Çok kısa (gürültü) veya çok uzun (kas hareketi/drift) olanları ele
                if duration < MIN_DURATION or duration > MAX_DURATION:
                    continue
                
                # Olayın tepe noktasını (Peak) bul
                # Event listesi orijinal sinyalin indexlerini tutar.
                # Sinyalin o aralıktaki en yüksek noktasını buluyoruz.
                local_peak_idx = np.argmax(abs_signal[event])
                global_peak_idx = event[local_peak_idx]
                timestamp = global_peak_idx / fs
                
                # ADIM 4: O1/O2 Artefakt Kontrolü (Aynı anda arkada da sinyal var mı?)
                is_artifact = False
                check_window = int(0.2 * fs) # Tepe noktasının +- 200ms etrafı
                
                start_chk = max(0, global_peak_idx - check_window)
                end_chk = min(len(signal), global_peak_idx + check_window)

                for o_chan in o_channels:
                    o_sig = self.edf_data.physical_signals[o_chan]
                    # O kanalında aynı anda yüksek genlik varsa bu kafa hareketidir
                    if np.max(np.abs(o_sig[start_chk:end_chk])) > ARTIFACT_THRESHOLD:
                        is_artifact = True
                        break
                
                if not is_artifact:
                    candidates.append(timestamp)

        # ADIM 5: Tekilleştirme (Deduplication)
        # FP1 ve FP2 aynı göz kırpmayı yakalamış olabilir, bunları birleştirelim.
        candidates.sort()
        final_blinks = []
        
        if candidates:
            last_time = candidates[0]
            final_blinks.append(last_time)
            
            for t in candidates[1:]:
                # Eğer bir önceki blink ile arasında 0.5 saniyeden az varsa kaydetme (aynı blinktir)
                if t - last_time > 0.5:
                    final_blinks.append(t)
                    last_time = t
                    
        return final_blinks

if __name__ == "__main__":
    # Test path
    # Assuming script is run from project root or inside blink_bot
    # Based on user context, project root is c:\Users\Librasyon\Desktop\Projects\edfbot
    # The sample file is at myEDFproject/sample/ma0844az_1-1+.edf
    
    # We need to construct the path relative to this script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Go up one level to edfbot, then down to myEDFproject/sample
    sample_file = os.path.join(current_dir, "..", "EDFlib", "sample", "ma0844az_1-1+.edf")
    
    if os.path.exists(sample_file):
        bot = BlinkDetector(sample_file)
        blinks = bot.detect_blinks()
        print("\nDetected Blink Times (seconds):")
        print(blinks)
        print(f"Total Blinks: {len(blinks)}")
    else:
        print(f"Error: Sample file not found at {sample_file}")
