import pandas as pd
import warnings
import traceback
from pandas.errors import SettingWithCopyWarning
warnings.simplefilter(action="ignore", category=SettingWithCopyWarning)
warnings.simplefilter(action='ignore', category=FutureWarning)
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import json
import time
import ast
from numpy.polynomial.polynomial import Polynomial
from scipy.interpolate import make_interp_spline
import sympy as sp
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from scipy.signal import correlate, savgol_filter, hilbert
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import sys
from Final_Displacement import Select_window
from datetime import datetime
time_program_started=time.time()



create_df=True #Set to make new file
#'FirstOscillation_281024.csv' 
density_gas = 16.49
mass = 6.33e-6
radius = 1.015e-3
ball_size = radius
ball_volume = (4 * np.pi * (radius) ** 3) / 3
initial_time = 5
end_time = 55
reading_column = ' Dev1/ai6'

book_density=density_gas
book_viscosity=1.2e-6 #Pas


#################################################
#Runing all files
if __name__ == "__main__":
    # Check if enough arguments are provided
    if len(sys.argv) != 4:
        print("Usage: python DisplacementAnalysis.py <Input_file> <output_file>")
        sys.exit(1)

    Input_file = sys.argv[1]  # The first argument is the input file path
    output_file = sys.argv[2]  # The second argument is the output file path
    amp_file_directory=sys.argv[3]


    # Check if the input file exists
    if not os.path.exists(Input_file):
        print(f"Error: Input file {Input_file} not found!")
        sys.exit(1)
    try:
        df = pd.read_csv(Input_file)
        print('started at', datetime.fromtimestamp(time_program_started))
    #Voltage to Displacement
    ##########################################
        Tracker_original=r'06-02-25 Horizontal\A052_02061247_C211\A052_02061247_C211.txt'
        #Tracker_original=r'FirstOscillation_281024.txt'
        Voltage_file=r'06-02-25 Horizontal\A052_02061247_C211\C11.csv'
        #Input_file='FirstOscillation_281024.csv'
        Tracker_File_cal=Tracker_original
        class Load_Calibration:
            def __init__(self, tracker_file, Voltage_file):
                self.Tdf=pd.read_csv(tracker_file, skiprows= 1, delim_whitespace=True, header=0, names=['t', 'x', 'y'])
                self.df=pd.read_csv(Voltage_file)
            def load_displacement(self, x):
                if Tracker_File_cal.endswith('.txt'):
                        self.Tdf=self.Tdf.dropna(axis=0, how='all')
                        self.Tdf=self.Tdf.dropna(axis=1, how='all')
                        self.Tdf=self.Tdf.apply(pd.to_numeric, errors='coerce')
                        self.Tdf['t']=self.Tdf['t']/2-self.Tdf['t'][0]/2
                        mask=(self.Tdf['t']>=initial_time) & (self.Tdf['t']<=end_time)
                        self.Tdf=self.Tdf[mask]
                        self.Tdf['x']=self.Tdf['x']-self.Tdf['x'].mean()
                        self.Tdf['t']=self.Tdf['t']-self.Tdf['t'].iloc[0]
                        self.Tdf[x]=self.Tdf[x]
                return self.Tdf['t'], self.Tdf[x]
            def load_voltage(self):
                Voltage_1=self.df[' Dev1/ai20']-self.df[' Dev1/ai20'].mean()
                Voltage_2=self.df[' Dev1/ai21']-self.df[' Dev1/ai21'].mean()
                Pressure=self.df[' Dev1/ai19'] + 1.3*10**-2
                Pressure=Pressure*10000
                Time=self.df['Elapsed time (s)']
                mask= (Time >= initial_time) & (Time<= end_time)
                Voltage_1, Voltage_2, Pressure, Time=Voltage_1[mask], Voltage_2[mask], Pressure[mask], Time[mask]
                Time=Time-Time.iloc[0]
                return Voltage_1, Voltage_2, Pressure, Time
            def load_voltage2(self):
                Voltage_1=self.df[' Dev1/ai6']-self.df[' Dev1/ai6'].mean()
                Voltage_2=self.df[' Dev1/ai7']-self.df[' Dev1/ai7'].mean()
                Pressure=self.df[' Dev1/ai19'] + 1.3*10**-2
                Pressure=Pressure*10000
                Time=self.df['Elapsed time (s)']
                mask= (Time >= 10) & (Time<= 60)
                Voltage_1, Voltage_2, Pressure, Time=Voltage_1[mask], Voltage_2[mask], Pressure[mask], Time[mask]
                Time=Time-Time.iloc[0]
                return Voltage_1, Voltage_2, Pressure, Time
            
        Tracker_Columns=Load_Calibration(Tracker_File_cal, Voltage_file).load_displacement('x')
        Voltage_cal_columns=Load_Calibration(Tracker_File_cal, Voltage_file).load_voltage2()
        T_t, T_x=Tracker_Columns
        V1, V2, P, V_t=Voltage_cal_columns
        if reading_column ==' Dev1/ai6':
            Voltage_input_columns=Load_Calibration(Tracker_File_cal, Input_file).load_voltage2()
        if reading_column ==' Dev1/ai20':
             Voltage_input_columns=Load_Calibration(Tracker_File_cal, Input_file).load_voltage()
        V1_in, V2_in, P_in, t_in=Voltage_input_columns
        if P_in.mean()>100000:
            gas=True
        else:
            gas=False
        o=2
        w=len(V1_in)//30
        drift1=savgol_filter(V1_in, w, o)
        V1_in=V1_in-drift1
        drift2=savgol_filter(V2_in, w, o)
        V2_in=V2_in-drift2
        Voltage_input_columns=V1_in, V2_in, P_in, t_in

        class Interpolate:
            def __init__(self, Voltage_Data_Columns, Tracker_Data_Columns):
                self.V_list=Voltage_Data_Columns
                self.T_list=Tracker_Data_Columns
            def interpolate(self):
                k=3
                V1, V2, VP, Vt=self.V_list
                Tt, Tx=self.T_list

                T_common=np.linspace(0, min(max(Tt), max(Vt)), max(len(Tt), len(Vt)))
                V1_spl=make_interp_spline(Vt, V1, k=k)
                V1_int=V1_spl(T_common)

                V2_spl=make_interp_spline(Vt, V2, k=k)
                V2_int=V2_spl(T_common)

                X_Spl=make_interp_spline(Tt, Tx, k=k)
                X_int=X_Spl(T_common)

                P_spl=make_interp_spline(Vt, VP, k=k)
                P_int=P_spl(T_common)

                return pd.DataFrame({'Time':T_common, 'Tracker': X_int, 'Voltage': V2_int, 'Pressure':P_int})

        Int_df=Interpolate(Voltage_cal_columns, Tracker_Columns).interpolate()


        class Corrector:
            def __init__(self, df):
                self.df = df

            def peaks(self, signal):
                peaks, _ = find_peaks(signal, height=np.max(signal)/1.5, distance=20)
                return peaks[0]

            def drift(self, voltage):
                o = 2
                w = len(voltage) // 30
                drift = savgol_filter(voltage, w, o)
                return voltage - drift

            def phase_fix(self, flip_tracker=True):
                self.df['Voltage'] = self.drift(self.df['Voltage'])

                tracker_signal = -self.df['Tracker'] if flip_tracker else self.df['Tracker']

                Peak_X = self.peaks(tracker_signal)
                Peak_V1 = self.peaks(self.df['Voltage'])

                shift = Peak_V1 - Peak_X

                # Trim based on shift
                if shift > 0:
                    self.df = self.df.iloc[shift:].reset_index(drop=True)
                elif shift < 0:
                    self.df = self.df.iloc[:shift].reset_index(drop=True)

                # Optional: align lengths if needed
                min_len = len(self.df)
                self.df = self.df.iloc[:min_len].reset_index(drop=True)
                return self.df
            

        corrected_df=Corrector(Int_df).phase_fix()
        input_df=pd.DataFrame({'Time':Voltage_input_columns[3], 'Voltage 1': Voltage_input_columns[0], 'Voltage 2':Voltage_input_columns[1], 'Pressure':Voltage_input_columns[2]})
        Int_input_df = Interpolate(Voltage_input_columns, Tracker_Columns).interpolate()

        def normalisation(df):
            V1=df['Voltage']
            V1_norm=(V1-V1.min())/(V1.max()-V1.min())
            df['Voltage Norm']=V1_norm-V1_norm.mean()
            return df

        class Calibrater:
            def __init__(self, df_cal, df_input):
                self.df_cal=normalisation(df_cal)
                self.df_in=normalisation(df_input)
            def period(self, df):
                time=df['Time']
                displacement=df['Tracker']
                dt=time[1]-time[0]
                n=len(displacement)
                fourier_result=np.fft.fft(displacement)
                frequencies=np.fft.fftfreq(n, d=dt)
                positives=frequencies[:n//2]
                amplitude=np.abs(fourier_result)[:n//2]
                peak_idx=np.argmax(amplitude)
                freq=positives[peak_idx]
                period=1/freq
                return period
            def peaks(self, signal):
                    peaks,_=find_peaks(signal, height=np.max(signal)/1.5)
                    return peaks[0]
            def calibration(self): 
                    period_cal=self.period(self.df_cal)*5
                    t=self.df_cal['Time']
                    V1=self.df_cal['Voltage Norm']
                    x=self.df_cal['Tracker']
                    first_peak=self.peaks(-x)
                    start_index=first_peak
                    end_index=np.argmax(t>t[start_index] +period_cal)

                    T = t[start_index:end_index]
                    x_T = x[start_index:end_index]
                    V1_T = V1[start_index:end_index]
                    poly_V1=np.polyfit(V1_T, x_T, deg=2)
                    fig, ax=plt.subplots(1, 1, dpi=300)
                    return poly_V1
            def apply_cal(self):
                    poly_1=self.calibration()
                    poly_1=np.poly1d(poly_1)
                    self.df_in['Displacement']=poly_1(self.df_in['Voltage Norm'])
                    self.df_in['Displacement']=self.df_in['Displacement']-self.df_in['Displacement'].mean()
                    return self.df_in



        calibrated_df=Calibrater(corrected_df, Int_input_df).apply_cal()
        print('Calibration Done')
        #Temmp Calibration 
        ###############################
        Pressure_to_Temperature_df=pd.read_csv('Saturdated_vapour_pressure.txt', header=None, names=['Temperature', 'Pressure'], delim_whitespace=True)


        class Int_Temperature:
            def __init__(self, df):
                self.df=df
                self.T=df['Temperature']
                self.P=df['Pressure']
            def interpolate(self, P):
                k=1
                T_spline=make_interp_spline(self.P, self.T, k)
                return T_spline(P)

        calibrated_df['Temperature']=Int_Temperature(Pressure_to_Temperature_df).interpolate(calibrated_df['Pressure'])

        #Density Interpolation 
        #########################

        Superfluid_Density_df=pd.read_csv('total_density.txt', header=None, names=['Temperature', 'Density'], delim_whitespace=True)

        class Int_Density:
            def __init__(self, df):
                self.df=df
                self.rho=df['Density']
                self.T=df['Temperature']
            def interpolate(self, T): #list or scalar
                k=1
                rho_spline=make_interp_spline(self.T, self.rho, k)
                return rho_spline(T)

        calibrated_df['Density']=Int_Density(Superfluid_Density_df).interpolate(calibrated_df['Temperature'])

        #Viscosity Interpolation
        ####################
        Viscosity_df=pd.read_csv('viscosity.txt', header=None, names=['Temperature', 'Viscosity', 'Kinematic Viscosity', 'Kinematic Viscosity 2'], delim_whitespace=True)
        Viscosity_df=Viscosity_df.drop(columns=['Kinematic Viscosity 2'])

        class Visc_int:
            def __init__(self, df):
                self.df=df
                self.T=df['Temperature']
                self.eta=df['Viscosity']
                self.nu=df['Kinematic Viscosity']
            def interpolate_viscosity(self, T):
                k=1
                eta_spline=make_interp_spline(self.T, self.eta, k)
                return eta_spline(T)
            def interpolate_kinematic(self, T):
                k=1
                nu_spline=make_interp_spline(self.T, self.nu, k)
                return nu_spline(T)


        calibrated_df['Expected Dynamic Viscosity']=Visc_int(Viscosity_df).interpolate_viscosity(calibrated_df['Temperature'])
        calibrated_df['Expected Kinematic Viscosity']=Visc_int(Viscosity_df).interpolate_kinematic(calibrated_df['Temperature'])

        if gas:
            calibrated_df['Temperature']=4.2
            calibrated_df['Density']=density_gas
            calibrated_df['Expected Dynamic Viscosity']=1.2*10**-6
            calibrated_df['Expected Kinematic Viscosity']=1.2*10**-6/density_gas
        print(time.time()-time_program_started, 'Seconds to Complete Calibration')
        ###################

        class sin_no_exp:
            def __init__(self, time, displacement):
                self.time=time
                self.displacement=displacement
            def sin_no_exp(self, t, A, omega, phi):
                return A * np.sin(omega * t + phi)
            def period(self):
                time=self.time
                displacement=self.displacement
                dt=time[1]-time[0]
                n=len(displacement)
                fourier_result=np.fft.fft(displacement)
                frequencies=np.fft.fftfreq(n, d=dt)
                positives=frequencies[:n//2]
                amplitude=np.abs(fourier_result)[:n//2]
                peak_idx=np.argmax(amplitude)
                freq=positives[peak_idx]
                period=1/freq
                return period
            def peaks(self, signal):
                    peaks,_=find_peaks(signal, height=np.max(signal)/2)
                    return peaks[0]
            def sin_curving(self):
                A_guess= np.ptp(self.displacement)/2
                period=self.period()
                omega_guess=2*np.pi/period
                phi_guess=0


                valid_mask = np.isfinite(self.time) & np.isfinite(self.displacement)
                time_filtered = self.time[valid_mask]
                displacement_filtered = self.displacement[valid_mask]
                

                initial_guess=[A_guess, omega_guess, phi_guess]
                try:
                    params, _ = curve_fit(self.sin_no_exp, time_filtered, displacement_filtered, initial_guess, maxfev=10000, bounds=([0, 0, -np.pi], [(self.displacement.max()-self.displacement.min())/2, np.inf, np.pi]))
                except RuntimeError:
                    params = initial_guess
                A, omega, phi=params
                return A, omega, phi
            def fitted_data(self):
                A, omega, phi=self.sin_curving()
                fitted_values=self.sin_no_exp(self.time, A, omega, phi)
                return fitted_values
        


        class velocity_sin:
            def __init__(self, fitted_time, fitted_displacement, Density, Viscosity):
                self.fitted_time=fitted_time.values
                self.fitted_displacement=fitted_displacement.values
                self.total_time=self.fitted_time[-1]
                self.rho=Density
                self.eta=Viscosity
            def process_window(self, window, total_time, period, n_periods):
                    window_time_data = []
                    amplitude_data = []
                    MSE_data = []
                    velocity_data = []
                    omega_data = []
                    phi_data = []
                    reynolds_data = []
                    min_window_size = period  
                    window = max(window, min_window_size)
                    step_size = window / 5
                    if step_size <= 0:  
                        raise ValueError("Step size must be greater than zero.")
                    n_windows = int(total_time // step_size)

                    start_times = np.arange(0, total_time, step_size)
                    end_times = start_times + window
                    end_times[end_times > total_time] = total_time

                    for i in range(n_windows):
                        start_time = start_times[i]
                        end_time = end_times[i]

                        if start_time >= total_time:
                            break

                        # Apply the mask to get the data in the current window
                        mask = (self.fitted_time >= start_time) & (self.fitted_time < end_time)
                        displacement_window = self.fitted_displacement[mask]
                        displacement_window=displacement_window-displacement_window.mean()
                        time_window = self.fitted_time[mask]
                        displacement_window = displacement_window[np.isfinite(displacement_window)]
                        time_window = time_window[np.isfinite(displacement_window)]
                        
                        

                        if len(displacement_window) > 0:
                            peaks, _ = find_peaks(displacement_window, prominence=displacement_window.max()/2)
                            troughs,_= find_peaks(-displacement_window, prominence=-displacement_window.max()/2)
                            if len(peaks) >0 and len(troughs) > 0:
                                first_peak=peaks[0]
                                first_trough=troughs[0]

                            if len(peaks) == 0:
                                continue
                            

                            # Find the peak closest to the middle of the window
                            mididx = len(displacement_window) // 2
                            peak_idx = np.argmin(np.abs(peaks - mididx))
                            peak_idx = peaks[peak_idx]

                            sine_function_window = sin_no_exp(time_window, displacement_window)
                            sine_values = sine_function_window.sin_curving()
                            omega = sine_values[1]  # Angular frequency
                            phi = sine_values[2]  # Phase Difference
                            A=np.max(displacement_window)
                            mse = (((A*np.sin(omega*time_window+phi)-displacement_window)**2)/len(displacement_window)).sum()
                            # Append mid time and velocity
                            window_time_data.append(start_time)
                            amplitude_data.append(A)
                            MSE_data.append(mse)
                            velocity_data.append(omega * A)
                            omega_data.append(omega)
                            phi_data.append(phi)
                            reynolds_data.append(omega * A * ball_size * self.rho.iloc[i] / self.eta.iloc[i])
                    return {
                        'Number of Periods': n_periods,
                        "Window Start Times (s)": window_time_data,
                        "Amplitudes": amplitude_data,
                        'MSE': np.mean(MSE_data),
                        'Reynolds Numbers': reynolds_data,
                        "Velocities": velocity_data,
                        "Omegas": omega_data,
                        'Phis': phi_data
                    }
            def vel_amp(self, num_periods, period):
                    windows = period * num_periods
                    num_periods_list = []
                    window_lengths = []
                    amplitudes = []
                    MSE = []
                    velocities = []
                    omegas = []
                    window_times = []
                    phis = []
                    reynolds_numbers = []
                    total_time = self.total_time

                    # Using ThreadPoolExecutor for parallel processing
                    with ThreadPoolExecutor() as executor:
                        future_to_window = {executor.submit(self.process_window, window, total_time, period, (int(window / period)) if period>0 and not np.isnan(period) else 1): window for window in windows}
                        total_windows=len(future_to_window)
                        for i, future in enumerate(as_completed(future_to_window), 1):
                            result = future.result()
                            print(f"Processed window {i} out of {total_windows}")
                            num_periods_list.append(result['Number of Periods'])
                            window_lengths.append(windows)
                            amplitudes.append(result['Amplitudes'])
                            MSE.append(result['MSE'])
                            velocities.append(result['Velocities'])
                            omegas.append(result['Omegas'])
                            window_times.append(result['Window Start Times (s)'])
                            phis.append(result['Phis'])
                            reynolds_numbers.append(result['Reynolds Numbers'])

                    result_df = pd.DataFrame({
                        'Number of Periods': num_periods_list,
                        "Window Start Times (s)": window_times,
                        "Amplitudes": amplitudes,
                        'MSE': MSE,
                        'Reynolds Numbers': reynolds_numbers,
                        "Velocities": velocities,
                        "Omegas": omegas,
                        'Phis': phis
                    })

                    return result_df

        T=calibrated_df['Time']
        Y=calibrated_df[f'Displacement']
        rho=calibrated_df['Density']
        rho_mean=rho.mean()
        mass=mass+(0.5)*rho_mean*(ball_volume)
        eta=calibrated_df['Expected Dynamic Viscosity']
        if create_df:
            sin=sin_no_exp(np.array(T), np.array(Y))
            omega=sin.sin_curving()[1]
            vel=velocity_sin(T, Y, rho, eta)
            Upper_T_num=250
            Lower_T_num=1
            n=np.linspace(Lower_T_num, Upper_T_num, Upper_T_num-Lower_T_num+1)
            period_guess=2*np.pi/omega #Windows guess based on total omega
            period_guess=period_guess
            
            omegas=vel.vel_amp(n, period_guess)['Omegas']
            omega_mean_list=omegas.apply(np.mean)
            periods=2*np.pi/omega_mean_list
            periods_array=periods.to_numpy()



            all_df=[]
            for i in range(len(n)):
                period=periods[i]
                new_df=vel.vel_amp(np.array([n[i]]), period)
                all_df.append(new_df)
                

        amp_df = pd.concat(all_df, ignore_index=True)

        amp_df.to_csv(amp_file_directory, index=False)
    

        ########################### Created a datafile to find the best windows for amplitude

        amp_df=pd.read_csv(amp_file_directory)
        final_df=calibrated_df
        final_df.to_csv(output_file)
        print('time taken= ', time.time()-time_program_started, ' seconds')


    except Exception as e:
            print(f"Error processing file {Input_file}: {e}")
            print(f"An error occurred: {e}")
            traceback.print_exc()
            sys.exit(1)

