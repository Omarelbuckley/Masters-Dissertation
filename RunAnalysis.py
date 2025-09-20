import os
import subprocess
import pandas as pd
import numpy as np
reading_column=' Dev1/ai6'
class Loopforfiles:
    def __init__(self, input_folder, output_folder):
        self.input=input_folder
        self.output=output_folder
        self.fs = 1000  # Sampling frequency (default 1000 Hz)
        self.freq_threshold = 0.1
        self.amplitude_threshold = 2e-2
        self.snr_threshold = 3
        if not os.path.exists(self.output):
            os.makedirs(self.output)
    def check_time(self, file_path):
        try:
            df=pd.read_csv(file_path)
            if 'Elapsed time (s)' in df.columns:
                max_time=df['Elapsed time (s)'].max()
                return max_time>=50
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
        return False
    def check_oscillations(self, data):
        n = len(data)
        f = np.fft.fftfreq(n, d=1/self.fs)  # Frequency bins
        fft_data = np.fft.fft(data)  # FFT of the data
        magnitude = np.abs(fft_data)  # Magnitude of the FFT
        
        # Find the dominant frequency
        peak_idx = np.argmax(magnitude[1:]) + 1  # Ignore the DC component at index 0
        dominant_freq = np.abs(f[peak_idx])
        if dominant_freq < self.freq_threshold:
            return False  # If frequency is too low (no oscillation)
        
        # Find amplitude (peak-to-peak)
        amplitude = np.ptp(data)  # Peak-to-peak amplitude
        if amplitude < self.amplitude_threshold:
            return False  # If amplitude is too low
        
        # Calculate SNR (Signal-to-Noise Ratio)
        noise_std = np.std(data)  # Standard deviation of the signal (used as noise estimate)
        snr = amplitude / noise_std
        if snr < self.snr_threshold:
            return False  # If SNR is too low
        
        return True  # If all conditions are met for clear oscillation
    
    def get_valid_files(self):
        valid_files=[]
        for filename in os.listdir(self.input):
            if filename.endswith('csv'):
                file_path=os.path.join(self.input, filename)
                if self.check_time(file_path):
                    try:
                        df=pd.read_csv(file_path)
                        if ' Dev1/ai6' in df.columns:
                            data=df[reading_column]
                            if self.check_oscillations(data):
                                print(f"Valid file found: {filename}")
                                valid_files.append(file_path)
                            else:
                                continue
                        else:
                            print(f"Skipping {filename}: No 'Voltage' column.")
                    except Exception as e:
                        print(f"Error processing {file_path}: {e}")
                else:
                    continue
        return valid_files

input_folder = 'Data'
output_folder = 'Data_out_Displacement_2'
analysis = 'DisplacementAnalysis.py'
Processer=Loopforfiles(input_folder, output_folder)
valid_files=Processer.get_valid_files()
if not valid_files:
    print('No files')
    exit()

processed_files=[]
current_index=1
for i, input_files in enumerate(valid_files):
    filename=os.path.basename(f'{current_index+1}.csv')
    amp_name=os.path.basename(f'{current_index}.csv')
    amp_file_path=os.path.join(output_folder, amp_name)
    output_file_path=os.path.join(output_folder, filename)
    try:
        result=subprocess.run(["python", "DisplacementAnalysis.py", input_files, output_file_path, amp_file_path], check=True, stdout=None, stderr=None)
        processed_files.append(filename)
        processed_files.append(amp_file_path)
        current_index+=2
        print(f"Successfully processed {input_files} and saved to {output_file_path}")
    except subprocess.CalledProcessError as e:
        continue
if len(processed_files) % 2 != 0:
    print("Warning: There are unmatched pairs of files. Removing the last file.")
    file_to_remove = processed_files.pop()

    # Remove the corresponding file from the output folder
    file_to_remove_path = os.path.join(output_folder, file_to_remove)
    if os.path.exists(file_to_remove_path):
        os.remove(file_to_remove_path)
        print(f"Removed {file_to_remove}")
    else:
        print(f"File {file_to_remove} does not exist in the output folder.")
    
