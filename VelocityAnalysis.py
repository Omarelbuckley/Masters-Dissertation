import numpy as np
import ast
import pandas as pd
from scipy.optimize import curve_fit
import sympy as sp
import matplotlib.pyplot as plt
import ast
from scipy import stats
from matplotlib.pyplot import figure
import scipy.optimize as opt
from scipy.interpolate import make_interp_spline, UnivariateSpline
from pandas.errors import SettingWithCopyWarning
import warnings
from scipy.signal import savgol_filter
warnings.simplefilter(action="ignore", category=SettingWithCopyWarning)
warnings.simplefilter(action='ignore', category=FutureWarning)
plt.rcParams.update({'font.size': 14})
original_mass=6.33e-6
radius=1.015e-3
ball_volume=(4*np.pi*(radius)**3)/3

plt.rcParams.update({'font.size': 14})
def C_reynolds(Reynolds):
    R=Reynolds
    return (21.12/R)+(6.3/(R**0.5))+0.25
def find_gamma(rho, Cof):
    r=(2.030e-3)/2
    return Cof*rho*np.pi*(r**2)/2

class GammaFitterSpline:
    def __init__(self, t, v, m, window_size, spline_smoothness=1e-4):
        """
        Compute gamma(t) from velocity using local log-slope approximation.

        Parameters:
        - t: time array
        - v: velocity array
        - m: mass of object
        - window_size: number of points in each local window
        - spline_smoothness: unused here, placeholder for future
        """
        self.t = np.array(t)
        self.v = np.array(v)
        self.m = m
        self.s = spline_smoothness
        self.window_size = window_size

    def compute_gamma(self):
        # Filter out non-positive velocities (log undefined there)
        mask = self.v > 0
        t_clean = self.t[mask]
        v_clean = self.v[mask]

        gamma = np.full(len(t_clean), np.nan)  # initialize output

        for i in range(self.window_size - 1, len(t_clean)):
            start = i - self.window_size + 1
            end = i + 1

            t_window = t_clean[start:end]
            v_window = v_clean[start:end]

            if len(t_window) < 2 or np.any(v_window <= 0):
                continue  # skip if log is invalid or window too small

            # Compute slope of log(v) over the window
            log_slope = (np.log(v_window[-1]) - np.log(v_window[0])) / (t_window[-1] - t_window[0])
            gamma_local = -self.m * log_slope

            gamma[i] = gamma_local

        self.gamma = gamma
        self.t_clean = t_clean
        return gamma

    def plot_results(self):
        if not hasattr(self, 'gamma'):
            self.compute_gamma()

        valid_mask = ~np.isnan(self.gamma)

        plt.figure(figsize=(10, 4))
        plt.plot(self.t_clean[valid_mask], self.gamma[valid_mask], label='γ(t)', color='crimson')
        plt.ylabel('Gamma (kg/s)')
        plt.xlabel('Time (s)')
        plt.title('Time-Dependent Damping Coefficient γ(t)')
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()



def velocity_fit(time, velocity, m):
    time=(time+1e-8)
    t=time
    V_norm=velocity/velocity[0]
    #gamma=((m*velocity[0]/V_norm)+(m/velocity[0]))/(velocity*time)
    gamma=((m/V_norm)-m)*(1/(velocity[0]*t))
    return gamma, velocity

def find_C(rho, gamma):
    r = (2.015e-3) / 2
    gamma = np.asarray(gamma)
    if rho == 0:
        return np.zeros_like(gamma)
    return 2 * gamma / (np.pi * rho * r**2)













SF_df=pd.read_csv('Rho_s.txt', header=None, names=['Temperature', 'Density'], delim_whitespace=True)
NF_df=pd.read_csv('Rho_n.txt', header=None, names=['Temperature', 'Density'], delim_whitespace=True)

def density_interpolation(T_in, T_cal, rho_cal):
    k=1
    rho_spline=make_interp_spline(T_cal, rho_cal, k)
    return rho_spline(T_in)
results=[]
graph_data = []

import numpy as np
import ast
import pandas as pd
from scipy.optimize import curve_fit
import sympy as sp
import matplotlib.pyplot as plt
import ast
from scipy import stats
from matplotlib.pyplot import figure
import scipy.optimize as opt


class Select_window:
            def __init__(self, amplitude_df):
                self.df=amplitude_df
                mean_sqaured_error=self.df['MSE']
                periods=self.df['Number of Periods']
                self.index=np.argmin(mean_sqaured_error)
                self.best_n=periods.iloc[self.index]
            def n(self):
                return self.best_n
            def pick_amp(self):
                Amplitudes =(ast.literal_eval(self.df['Amplitudes'].iloc[self.best_n]))
                Times = (ast.literal_eval(self.df['Window Start Times (s)'].iloc[self.best_n]))
                return np.array(Times), np.array(Amplitudes)
            def exp_curve(self, t, A, alpha):
                return A*np.exp(-t*alpha)
            def exp_curve_fit(self):
                Times, Amplitudes=self.pick_amp()
                if Times is None or Amplitudes  is None:
                    print("Skipping curve fit due to parsing error.")
                    return None, None, None
                Initial_guess_A=Amplitudes[0]
                Time_1=Times[0]
                Time_2=Times[-1]
                Amplitude_1=Amplitudes[0]
                Amplitudes_2=Amplitudes[-1]
                Initial_guess_alpha=np.log(Amplitude_1/Amplitudes_2)/(Time_2-Time_1)
                Initial_guess=[Initial_guess_A, Initial_guess_alpha]
                params, cov=curve_fit(self.exp_curve, Times, Amplitudes, p0=Initial_guess, maxfev=10000)
                A, alpha=params
                Amplitude_fit=self.exp_curve(Times, A, alpha)
                return Amplitude_fit, alpha, cov
            def alpha_finder(self):
                _, alpha,_=self.exp_curve_fit()
                return alpha
            def visc_finder(self, density, radius, mass, alpha):
                angular_frequency = np.array(ast.literal_eval(self.df['Omegas'].iloc[self.best_n]))
                angular_frequency=(angular_frequency).mean()
                density=np.array(density).mean()
                visc=sp.symbols('eta')
                delta=(2* visc/ density * angular_frequency)**0.5
                tau=1/alpha
                LHS=6*sp.pi*visc*radius*(1+(radius/delta))
                RHS=2*mass/tau
                eta_solutions=sp.solve(LHS-RHS)
                return np.array(eta_solutions).item()
            def visc_simple(self, radius, mass, alpha):
                tau=1/alpha
                return (2*mass/(6*tau* np.pi * radius))
            def visc_diff(self, density, radius, mass, alpha):
                Viscosity=self.visc_finder(density, radius, mass, alpha)
                Simple_Viscosity=self.visc_simple(radius, mass, alpha)
                #Find percentage difference
                Percentage_difference=np.abs((Viscosity-Simple_Viscosity)/Viscosity)*100
                return Percentage_difference
            def visc_diff_check(self, df, density, radius, mass, alpha):
                alpha=self.alpha_finder()
                calculated_dynamic=self.visc_finder(density, radius, mass, alpha)
                df['Calculated Dynamic Viscosity']=np.full(len(df), calculated_dynamic)
                df['Dynamic Percentage Difference']=100*np.abs((df['Calculated Dynamic Viscosity']-df['Expected Dynamic Viscosity'])/df['Expected Dynamic Viscosity'])
                simple_dynamic=self.visc_simple(radius, mass, alpha)
                df['Calculated Simple Dynamic Viscosity']=np.full(len(df), simple_dynamic)
                df['Simple Dynamic Percentage Difference']=100*np.abs((df['Calculated Simple Dynamic Viscosity']-df['Expected Dynamic Viscosity'])/df['Expected Dynamic Viscosity'])
                calculated_kinematic=calculated_dynamic/(density.mean())
                df['Calculated Kinematic Viscosity']=np.full(len(df), calculated_kinematic)
                df['Kinematic Percentage Difference']=100*np.abs((df['Calculated Kinematic Viscosity']- df['Expected Kinematic Viscosity'])/df['Expected Kinematic Viscosity'])
                simple_kinematic=self.visc_simple(radius, mass, alpha)/(density).mean()
                df['Calculated Simple Kinematic Viscosity']=np.full(len(df), simple_kinematic)
                df['Simple Kinematic Percentage Difference']=100*np.abs((df['Calculated Simple Kinematic Viscosity']-df['Expected Kinematic Viscosity'])/df['Expected Kinematic Viscosity'])
                return df   



for b in range (0,10):
    a=2*b+1
    try:
        df1=pd.read_csv(f'Data_out_Displacement_2/{a+1}.csv')
        df2=pd.read_csv(f'Data_out_Displacement_2/{a}.csv')
        Temp=df1['Temperature'].mean()
        if 2.17 <= Temp <= 4.2:
            continue
        density_total=df1['Density'].mean()
        mass=original_mass+(0.5)*density_total*(ball_volume)
        t=df1['Time']
        selector=Select_window(df2)
        alpha=selector.alpha_finder()
        df1=selector.visc_diff_check(df1, df1['Density'], radius, mass, alpha)
        visc=df1[['Expected Dynamic Viscosity']]
        n=1
        T=np.array(ast.literal_eval(df2['Window Start Times (s)'][n]))
        R=ast.literal_eval(df2['Reynolds Numbers'][n])
        V=np.array(ast.literal_eval(df2['Velocities'][n]))
        V=savgol_filter(V, window_length=len(V)//15, polyorder=1)
        slope, intercept, r_value, p_value, std_err=stats.linregress(T, np.log(R))
        rey_fit = np.exp(T * slope + intercept)

        figure( dpi=300)
        plt.grid()
        ax=plt.gca()
        ax.set_yscale('log')
        plt.scatter(T, (R), label='Reynolds Numbers', c='hotpink')
        plt.plot(T, np.exp(T*slope+intercept), c='blue', label='Linear Fit')
        plt.title('Reybolds Numbers')
        plt.xlabel('Time')
        plt.ylabel('Reynolds Numbers')
        plt.legend()
        plt.savefig(f'Graphs/Reynolds/Reynolds Numbers for T={round(Temp.mean(), 4)}.png', format='png', dpi=300)
        plt.close('all')
        if Temp > 2.17:
            normal_rho=16.49
        else:
            normal_rho=density_interpolation(Temp, NF_df['Temperature'], (NF_df['Density']))
        if Temp >2.17:
            super_rho=0
        else:
            super_rho=density_interpolation(Temp, SF_df['Temperature'], (SF_df['Density']))

        gamma_fitter=GammaFitterSpline(T, V, mass,window_size=5)
        gamma_values=gamma_fitter.compute_gamma()
        #gamma_fitter.plot_results()
        gamma, vel=velocity_fit(T, V, mass)
        #gamma=gamma_values
        C_N=find_C(normal_rho, gamma)
        C_S=find_C(super_rho, gamma)
        C_T=find_C(density_total, gamma)
        
        C=C_reynolds(np.array(R))
        results.append({'Temperature': Temp, 'Total Density':density_total, 'Gamma fit':gamma, 'Gamma Calculation Total': find_gamma(density_total, C), 
        'Gamma Calculation Normal Density':find_gamma(normal_rho, C), 
        'Gamma Calculation Super Density':find_gamma(super_rho, C), 'Drag Cof Norm':C_N
        ,'Drag Cof Super':C_S, 'Drag Cof Total':C_T, 'Drag Cof Measured':C, 'Time':T, 'Rey':R, 'Viscosity':visc, 'Velocity':V})
        
        
        graph_data.append({
        'Temperature': Temp,
        'Reynolds Numbers': R,
        'Time': T,
        'Reynolds Linear Fit': np.exp(T * slope + intercept),
        'Velocities': V})
        figure(dpi=300)
        ax=plt.gca()
        ax.set_yscale('log')
        plt.grid()
        plt.scatter(T, (V), label='Velocity', c='hotpink')
        plt.title('Velocity')
        plt.xlabel('Time')
        plt.ylabel('Velocity')
        plt.legend()
        plt.savefig(f'Graphs/Velocity/Velocity for T={round(Temp.mean(), 4)}, gamma = {round(gamma.mean(), 7)}.png', format='png', dpi=300)
        
        plt.close('all')
        plt.plot(df1['Time'], df1['Displacement'])
        plt.savefig(f'Graphs/Displacement/Displacement {Temp.mean()}.png', format='png', dpi=300)
        plt.close('all')
    except FileNotFoundError:
        print(f'file{a} is over')

plt.close('all')

df_results=pd.DataFrame(results)
df_results=df_results[(df_results['Temperature']<=2.17) | (df_results['Temperature']>=4.19)]
df_results = df_results.sort_values(by='Temperature', )
df_results=df_results.reset_index(drop=True)

Temperature=df_results['Temperature']




gamma_calc_normal=df_results['Gamma Calculation Normal Density']
gamma_calc_total=df_results['Gamma Calculation Total']
gamma_calc_super=df_results['Gamma Calculation Super Density']
gamma_fit=df_results['Gamma fit']
df_results['Percentage Difference Super Density']=100*np.abs((gamma_calc_super-gamma_fit)/gamma_calc_super)
df_results['Percentage Difference Total']=100*np.abs((gamma_calc_total-gamma_fit)/gamma_calc_total)
df_results['Percentage Difference Normal Density']=100*np.abs((gamma_calc_normal-gamma_fit)/gamma_calc_normal)

graph_df = pd.DataFrame(graph_data)
graph_df.to_csv('Data_out/graph_data.csv', index=False)
print(graph_df)
# Save the results
df_results.to_csv('Data_out/gamma_data.csv', index=False)
fig, ax = plt.subplots(layout='constrained')
width=0.25
multiplier=0
spacing=0.2
ax.grid()
index=np.arange(len(Temperature)) * (1+spacing)
colors=['hotpink', 'green', 'blue', 'red']





df_filtered = df_results[Temperature < 4.1]
Temperature_filtered = Temperature[Temperature < 4.1]




#graph_df=graph_df.iloc[::2].reset_index(drop=True)
Temperatures=graph_df['Temperature']
n=0



Time=graph_df['Time']
Reynolds=graph_df['Reynolds Numbers']
Velocity=graph_df['Velocities']
Reynolds_fit=graph_df['Reynolds Linear Fit']
print(graph_df)

fig, (ax1, ax2)=plt.subplots(1, 2, layout='tight',dpi=300)
ax1.scatter(Time[0], Velocity[0], color='r', label='Velocity', s=2)
ax1.set_ylabel(f'Velocity (m/s)')
ax1.set_xlabel('Time (s)')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel(f'Velocity (m/s)')
ax1.set_title(f'Recorded Velocity for T={round(Temperatures[0], 2)} K')
ax2.set_title(f'Recorded Velocity for T={round(Temperatures[3], 2)} K')
ax2.scatter(Time[3], Velocity[3], color='g', label='Velocity', s=2)
ax1.legend()
ax2.legend()
plt.savefig('Graphs/Velocity/Vel_comp.png', format='png', dpi=300)
plt.close('all')


fig, (ax1, ax2)=plt.subplots(1, 2, layout='tight',dpi=300)
ax1.scatter(Time[0], Reynolds[0], color='r', label='Velocity', s=2)
ax1.set_ylabel(f'Reynolds Number')
ax1.set_xlabel('Time (s)')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel(f'Reynolds Number')
ax1.set_title(f'Reynolds Number for T={round(Temperatures[0], 2)} K')
ax2.set_title(f'Reynolds Number for T={round(Temperatures[3], 2)} K')
ax1.semilogy(Time[0], Reynolds_fit[0], color='b', label='Reynolds Number Fit')
ax2.semilogy(Time[3], Reynolds_fit[3], color='hotpink', label='Reynolds Number Fit')
ax2.scatter(Time[3], Reynolds[3], color='g', label='Reynolds Number', s=2)
ax1.legend()
ax2.legend()
plt.savefig('Graphs/Reynolds/Rey_comp.png', format='png', dpi=300)

