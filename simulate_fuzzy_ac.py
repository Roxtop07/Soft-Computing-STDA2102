#!/usr/bin/env python3
"""
Intelligent Air Conditioning Control System using Fuzzy Logic (Mamdani Model)
Course: Soft Computing (EL1) - STDA2102
Jagran Lakecity University

Simulates:
1. Fuzzy Membership Functions (Inputs: Temperature, Humidity; Outputs: Compressor Speed, Fan Speed)
2. Mamdani Fuzzy Inference Engine (20 Psychrometric Rules)
3. 3D Control Surface Response
4. Dynamic 24-Hour Diurnal Climate Simulation (Fuzzy Inverter vs Conventional On-Off Thermostat)
5. Defuzzification Technique Comparative Analysis (Centroid, Bisector, MOM, SOM, LOM)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Set output directory for figures
OUTPUT_DIR = "/Users/manish/.gemini/antigravity/scratch/fuzzy_air_conditioner/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# 1. FUZZY SYSTEM SETUP
# -----------------------------------------------------------------------------
# Define Universes of Discourse
temp_range = np.linspace(10, 45, 351)      # 10 to 45 deg C
humidity_range = np.linspace(10, 100, 361) # 10 to 100%
compressor_range = np.linspace(0, 100, 201)# 0 to 100% speed / power
fan_range = np.linspace(0, 100, 201)       # 0 to 100% fan speed

# Antecedents (Inputs)
temperature = ctrl.Antecedent(temp_range, 'temperature')
humidity = ctrl.Antecedent(humidity_range, 'humidity')

# Consequents (Outputs)
compressor = ctrl.Consequent(compressor_range, 'compressor', defuzzify_method='centroid')
fan = ctrl.Consequent(fan_range, 'fan', defuzzify_method='centroid')

# Membership Functions: Temperature
temperature['very_cold'] = fuzz.trapmf(temperature.universe, [10, 10, 13, 17])
temperature['cold'] = fuzz.trimf(temperature.universe, [15, 19, 23])
temperature['comfortable'] = fuzz.trimf(temperature.universe, [21, 24, 27])
temperature['warm'] = fuzz.trimf(temperature.universe, [25, 29, 34])
temperature['hot'] = fuzz.trapmf(temperature.universe, [31, 37, 45, 45])

# Membership Functions: Humidity
humidity['low'] = fuzz.trapmf(humidity.universe, [10, 10, 25, 40])
humidity['comfortable'] = fuzz.trimf(humidity.universe, [32, 50, 65])
humidity['high'] = fuzz.trimf(humidity.universe, [55, 72, 85])
humidity['very_high'] = fuzz.trapmf(humidity.universe, [78, 88, 100, 100])

# Membership Functions: Compressor Speed (%)
compressor['off'] = fuzz.trapmf(compressor.universe, [0, 0, 5, 15])
compressor['low'] = fuzz.trimf(compressor.universe, [10, 25, 40])
compressor['medium'] = fuzz.trimf(compressor.universe, [30, 50, 70])
compressor['high'] = fuzz.trimf(compressor.universe, [60, 75, 90])
compressor['maximum'] = fuzz.trapmf(compressor.universe, [80, 95, 100, 100])

# Membership Functions: Fan Speed (%)
fan['quiet'] = fuzz.trapmf(fan.universe, [0, 0, 12, 25])
fan['low'] = fuzz.trimf(fan.universe, [20, 38, 52])
fan['medium'] = fuzz.trimf(fan.universe, [45, 60, 75])
fan['high'] = fuzz.trimf(fan.universe, [68, 80, 92])
fan['turbo'] = fuzz.trapmf(fan.universe, [82, 94, 100, 100])

# -----------------------------------------------------------------------------
# 2. RULE BASE DEFINITION (20 Mamdani Rules)
# -----------------------------------------------------------------------------
rules = [
    # Very Cold conditions
    ctrl.Rule(temperature['very_cold'] & humidity['low'], (compressor['off'], fan['quiet'])),
    ctrl.Rule(temperature['very_cold'] & humidity['comfortable'], (compressor['off'], fan['quiet'])),
    ctrl.Rule(temperature['very_cold'] & humidity['high'], (compressor['low'], fan['low'])),
    ctrl.Rule(temperature['very_cold'] & humidity['very_high'], (compressor['low'], fan['low'])),

    # Cold conditions
    ctrl.Rule(temperature['cold'] & humidity['low'], (compressor['off'], fan['quiet'])),
    ctrl.Rule(temperature['cold'] & humidity['comfortable'], (compressor['off'], fan['low'])),
    ctrl.Rule(temperature['cold'] & humidity['high'], (compressor['low'], fan['low'])),
    ctrl.Rule(temperature['cold'] & humidity['very_high'], (compressor['medium'], fan['medium'])),

    # Comfortable conditions
    ctrl.Rule(temperature['comfortable'] & humidity['low'], (compressor['low'], fan['low'])),
    ctrl.Rule(temperature['comfortable'] & humidity['comfortable'], (compressor['low'], fan['medium'])),
    ctrl.Rule(temperature['comfortable'] & humidity['high'], (compressor['medium'], fan['medium'])),
    ctrl.Rule(temperature['comfortable'] & humidity['very_high'], (compressor['high'], fan['high'])),

    # Warm conditions
    ctrl.Rule(temperature['warm'] & humidity['low'], (compressor['medium'], fan['medium'])),
    ctrl.Rule(temperature['warm'] & humidity['comfortable'], (compressor['medium'], fan['high'])),
    ctrl.Rule(temperature['warm'] & humidity['high'], (compressor['high'], fan['high'])),
    ctrl.Rule(temperature['warm'] & humidity['very_high'], (compressor['maximum'], fan['turbo'])),

    # Hot conditions
    ctrl.Rule(temperature['hot'] & humidity['low'], (compressor['high'], fan['high'])),
    ctrl.Rule(temperature['hot'] & humidity['comfortable'], (compressor['maximum'], fan['high'])),
    ctrl.Rule(temperature['hot'] & humidity['high'], (compressor['maximum'], fan['turbo'])),
    ctrl.Rule(temperature['hot'] & humidity['very_high'], (compressor['maximum'], fan['turbo']))
]

# Control system creation
ac_ctrl = ctrl.ControlSystem(rules)
ac_sim = ctrl.ControlSystemSimulation(ac_ctrl)

print("Fuzzy Logic Air Conditioner Control System compiled successfully with 20 rules.")

# -----------------------------------------------------------------------------
# 3. PLOT 1: MEMBERSHIP FUNCTIONS
# -----------------------------------------------------------------------------
def plot_membership_functions():
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Fuzzy Membership Functions for Intelligent Air Conditioning System", fontsize=16, fontweight='bold')

    # Temperature MFs
    axs[0, 0].set_title("(a) Ambient Temperature (°C) Input", fontweight='bold')
    for label in temperature.terms:
        axs[0, 0].plot(temp_range, temperature[label].mf, label=label.capitalize(), linewidth=2)
    axs[0, 0].set_xlabel("Temperature (°C)")
    axs[0, 0].set_ylabel("Degree of Membership")
    axs[0, 0].set_xlim([10, 45])
    axs[0, 0].set_ylim([0, 1.05])
    axs[0, 0].grid(True, linestyle='--', alpha=0.6)
    axs[0, 0].legend(loc='upper right')

    # Humidity MFs
    axs[0, 1].set_title("(b) Relative Humidity (%) Input", fontweight='bold')
    for label in humidity.terms:
        axs[0, 1].plot(humidity_range, humidity[label].mf, label=label.capitalize().replace('_', ' '), linewidth=2)
    axs[0, 1].set_xlabel("Relative Humidity (%)")
    axs[0, 1].set_ylabel("Degree of Membership")
    axs[0, 1].set_xlim([10, 100])
    axs[0, 1].set_ylim([0, 1.05])
    axs[0, 1].grid(True, linestyle='--', alpha=0.6)
    axs[0, 1].legend(loc='upper right')

    # Compressor Speed MFs
    axs[1, 0].set_title("(c) Compressor Inverter Speed (%) Output", fontweight='bold')
    for label in compressor.terms:
        axs[1, 0].plot(compressor_range, compressor[label].mf, label=label.capitalize(), linewidth=2)
    axs[1, 0].set_xlabel("Compressor Speed / Duty Cycle (%)")
    axs[1, 0].set_ylabel("Degree of Membership")
    axs[1, 0].set_xlim([0, 100])
    axs[1, 0].set_ylim([0, 1.05])
    axs[1, 0].grid(True, linestyle='--', alpha=0.6)
    axs[1, 0].legend(loc='upper right')

    # Fan Speed MFs
    axs[1, 1].set_title("(d) Blower / Fan Speed (%) Output", fontweight='bold')
    for label in fan.terms:
        axs[1, 1].plot(fan_range, fan[label].mf, label=label.capitalize(), linewidth=2)
    axs[1, 1].set_xlabel("Fan Speed (%)")
    axs[1, 1].set_ylabel("Degree of Membership")
    axs[1, 1].set_xlim([0, 100])
    axs[1, 1].set_ylim([0, 1.05])
    axs[1, 1].grid(True, linestyle='--', alpha=0.6)
    axs[1, 1].legend(loc='upper right')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    filepath = os.path.join(OUTPUT_DIR, "fig1_membership_functions.png")
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved: {filepath}")

plot_membership_functions()

# -----------------------------------------------------------------------------
# 4. PLOT 2 & 3: 3D CONTROL SURFACES
# -----------------------------------------------------------------------------
def plot_control_surfaces():
    t_grid, h_grid = np.meshgrid(np.linspace(10, 45, 30), np.linspace(10, 100, 30))
    comp_surf = np.zeros_like(t_grid)
    fan_surf = np.zeros_like(t_grid)

    for i in range(t_grid.shape[0]):
        for j in range(t_grid.shape[1]):
            ac_sim.input['temperature'] = t_grid[i, j]
            ac_sim.input['humidity'] = h_grid[i, j]
            ac_sim.compute()
            comp_surf[i, j] = ac_sim.output['compressor']
            fan_surf[i, j] = ac_sim.output['fan']

    # 3D Compressor Speed Surface
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    surf1 = ax.plot_surface(t_grid, h_grid, comp_surf, cmap='coolwarm', edgecolor='none', alpha=0.9)
    ax.set_title("3D Control Surface: Compressor Speed vs (Temperature, Humidity)", fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel("Temperature (°C)", labelpad=10)
    ax.set_ylabel("Humidity (%)", labelpad=10)
    ax.set_zlabel("Compressor Speed (%)", labelpad=10)
    fig.colorbar(surf1, ax=ax, shrink=0.5, aspect=10, label="Compressor Speed (%)")
    ax.view_init(elev=28, azim=-125)
    filepath = os.path.join(OUTPUT_DIR, "fig2_compressor_surface.png")
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved: {filepath}")

    # 3D Fan Speed Surface
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    surf2 = ax.plot_surface(t_grid, h_grid, fan_surf, cmap='viridis', edgecolor='none', alpha=0.9)
    ax.set_title("3D Control Surface: Fan Speed vs (Temperature, Humidity)", fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel("Temperature (°C)", labelpad=10)
    ax.set_ylabel("Humidity (%)", labelpad=10)
    ax.set_zlabel("Fan Speed (%)", labelpad=10)
    fig.colorbar(surf2, ax=ax, shrink=0.5, aspect=10, label="Fan Speed (%)")
    ax.view_init(elev=28, azim=-125)
    filepath = os.path.join(OUTPUT_DIR, "fig3_fan_surface.png")
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved: {filepath}")

plot_control_surfaces()

# -----------------------------------------------------------------------------
# 5. PLOT 4: DYNAMIC 24-HOUR SIMULATION (FUZZY VS ON-OFF THERMOSTAT)
# -----------------------------------------------------------------------------
def simulate_24h_dynamics():
    # 24 hours simulation in 5-minute increments (288 time steps)
    time_hours = np.linspace(0, 24, 288)

    # Ambient outdoor weather profile (hot sunny summer day with afternoon peak)
    ambient_temp = 25.0 + 13.0 * np.sin(np.pi * (time_hours - 8) / 14) * (time_hours >= 6) * (time_hours <= 20) \
                   + 3.0 * np.sin(np.pi * time_hours / 24)
    ambient_temp = np.clip(ambient_temp, 22.0, 41.5)

    ambient_humidity = 70.0 - 25.0 * np.sin(np.pi * (time_hours - 6) / 14) * (time_hours >= 6) * (time_hours <= 20)
    ambient_humidity = np.clip(ambient_humidity, 40.0, 85.0)

    # Room thermal model parameters
    # dT/dt = (T_ambient - T_room)/R_thermal - CoolingPower / C_thermal + Q_internal
    R_th = 2.2      # Thermal resistance of walls (deg C / kW)
    C_th = 18.0     # Thermal capacitance of room air and furniture (kJ / deg C)
    Q_internal = 0.5# Internal sensible heat (occupants, electronics) in kW
    max_cooling_kW = 3.5  # 1-ton AC equivalent ~ 3.5 kW maximum cooling capacity
    setpoint = 24.0 # Target setpoint in deg C

    dt_h = 24.0 / 288 # 0.0833 hr = 5 min

    # Arrays for Conventional On-Off System
    t_conv = np.zeros(len(time_hours))
    p_conv = np.zeros(len(time_hours)) # Compressor power (kW)
    t_conv[0] = 31.0 # Initial room temp
    conv_state = True # AC currently running?
    deadband = 1.0    # Turns off at Setpoint - 0.5, turns on at Setpoint + 0.5

    # Arrays for Fuzzy Inverter System
    t_fuzzy = np.zeros(len(time_hours))
    p_fuzzy = np.zeros(len(time_hours))
    comp_speed_fuzzy = np.zeros(len(time_hours))
    t_fuzzy[0] = 31.0

    for k in range(len(time_hours) - 1):
        # 1. Conventional On-Off AC logic
        if conv_state and t_conv[k] <= (setpoint - deadband / 2.0):
            conv_state = False
        elif not conv_state and t_conv[k] >= (setpoint + deadband / 2.0):
            conv_state = True

        p_conv[k] = 1.4 if conv_state else 0.05 # Rated 1.4 kW when ON, 50W standby
        cooling_conv = max_cooling_kW if conv_state else 0.0
        # Euler thermal integration
        dT_conv = ((ambient_temp[k] - t_conv[k]) / R_th + Q_internal - cooling_conv) / (C_th * 1.5) * dt_h * 60
        t_conv[k+1] = t_conv[k] + dT_conv

        # 2. Fuzzy Inverter AC logic
        ac_sim.input['temperature'] = t_fuzzy[k]
        ac_sim.input['humidity'] = ambient_humidity[k]
        ac_sim.compute()
        c_speed = ac_sim.output['compressor'] # 0 to 100%
        comp_speed_fuzzy[k] = c_speed

        # Power non-linearly depends on compressor speed (inverters have higher COP at partial loads)
        # Full speed = 1.4 kW; at 40% speed, power is ~0.35 kW
        p_fuzzy[k] = 0.05 + 1.35 * (c_speed / 100.0) ** 1.3
        cooling_fuzzy = max_cooling_kW * (c_speed / 100.0)
        dT_fuzzy = ((ambient_temp[k] - t_fuzzy[k]) / R_th + Q_internal - cooling_fuzzy) / (C_th * 1.5) * dt_h * 60
        t_fuzzy[k+1] = t_fuzzy[k] + dT_fuzzy

    p_conv[-1] = p_conv[-2]
    p_fuzzy[-1] = p_fuzzy[-2]
    comp_speed_fuzzy[-1] = comp_speed_fuzzy[-2]

    # Calculate Cumulative Energy Consumption (kWh)
    energy_conv = np.cumsum(p_conv) * dt_h
    energy_fuzzy = np.cumsum(p_fuzzy) * dt_h
    savings_pct = (energy_conv[-1] - energy_fuzzy[-1]) / energy_conv[-1] * 100.0

    # Plot Comparison
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    fig.suptitle("24-Hour Dynamic Simulation: Conventional On-Off vs Fuzzy Inverter Control", fontsize=15, fontweight='bold')

    # Subplot 1: Temperature Trajectory
    ax1.plot(time_hours, ambient_temp, 'k--', label="Outdoor Ambient Temp (°C)", alpha=0.5, linewidth=1.5)
    ax1.plot(time_hours, t_conv, 'r-', label="Conventional On-Off Thermostat (Oscillating)", linewidth=1.8)
    ax1.plot(time_hours, t_fuzzy, 'b-', label="Fuzzy Logic Inverter Control (Smooth)", linewidth=2.2)
    ax1.axhline(setpoint, color='g', linestyle=':', label=f"User Comfort Setpoint ({setpoint}°C)")
    ax1.fill_between(time_hours, setpoint - 1.0, setpoint + 1.0, color='g', alpha=0.1, label="Comfort Band (±1°C)")
    ax1.set_ylabel("Room Temp (°C)", fontweight='bold')
    ax1.set_ylim([20, 36])
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='upper right', framealpha=0.9)
    ax1.set_title("(a) Thermal Comfort Regulation", fontweight='bold', loc='left')

    # Subplot 2: Power Demand Profile
    ax2.plot(time_hours, p_conv, 'r-', label="Conventional AC Power Draw (Frequent cycling)", alpha=0.8, linewidth=1.4)
    ax2.plot(time_hours, p_fuzzy, 'b-', label="Fuzzy Inverter Power Draw (Modulated)", linewidth=2.0)
    ax2.set_ylabel("Power Demand (kW)", fontweight='bold')
    ax2.set_ylim([0, 1.7])
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(loc='upper right', framealpha=0.9)
    ax2.set_title("(b) Compressor Power Profile & Cycling Behavior", fontweight='bold', loc='left')

    # Subplot 3: Cumulative Energy Consumption
    ax3.plot(time_hours, energy_conv, 'r--', label=f"Conventional Total Energy: {energy_conv[-1]:.2f} kWh", linewidth=2)
    ax3.plot(time_hours, energy_fuzzy, 'b-', label=f"Fuzzy Inverter Total Energy: {energy_fuzzy[-1]:.2f} kWh", linewidth=2.2)
    ax3.fill_between(time_hours, energy_fuzzy, energy_conv, color='green', alpha=0.25,
                     label=f"Net Energy Savings: {savings_pct:.1f}% Reduction")
    ax3.set_xlabel("Time of Day (Hours: 0 to 24)", fontweight='bold')
    ax3.set_ylabel("Energy Used (kWh)", fontweight='bold')
    ax3.grid(True, linestyle='--', alpha=0.6)
    ax3.legend(loc='upper left', framealpha=0.9)
    ax3.set_title("(c) Cumulative Energy Consumption & Efficiency", fontweight='bold', loc='left')

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    filepath = os.path.join(OUTPUT_DIR, "fig4_dynamic_simulation_comparison.png")
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved: {filepath} | Energy Savings: {savings_pct:.2f}%")
    return savings_pct, energy_conv[-1], energy_fuzzy[-1]

savings, e_conv, e_fuzzy = simulate_24h_dynamics()

# -----------------------------------------------------------------------------
# 6. PLOT 5: DEFUZZIFICATION METHOD COMPARISON
# -----------------------------------------------------------------------------
def compare_defuzzification():
    # Representative Operating Point: Warm & Humid monsoon condition
    test_temp = 32.0 # 32 deg C
    test_hum = 75.0  # 75% RH

    methods = ['centroid', 'bisector', 'mom', 'som', 'lom']
    method_names = {
        'centroid': 'Centroid (Center of Gravity)',
        'bisector': 'Bisector of Area',
        'mom': 'Mean of Maximum (MOM)',
        'som': 'Smallest of Maximum (SOM)',
        'lom': 'Largest of Maximum (LOM)'
    }

    # Manual aggregation of output membership to demonstrate defuzzification mathematically
    # Degree of memberships for inputs
    t_val = test_temp
    h_val = test_hum

    # Evaluate membership of inputs
    mu_temp = {k: fuzz.interp_membership(temp_range, temperature[k].mf, t_val) for k in temperature.terms}
    mu_hum = {k: fuzz.interp_membership(humidity_range, humidity[k].mf, h_val) for k in humidity.terms}

    # Aggregate rule outputs for compressor
    aggregated = np.zeros_like(compressor_range)
    fired_rules = []

    for r in rules:
        # Each rule has antecedent & consequent
        # We find rule strength using min operator
        terms_ant = r.antecedent
        # In skfuzzy, rule string or evaluation
        # Let's compute manually according to our 20 rules
        pass

    # We can use skfuzzy defuzz directly
    # Build aggregated fuzzy set for test point
    # Fired rules for 32C and 75% RH:
    # 32C belongs to 'warm' and 'hot'
    # 75% belongs to 'high' and 'very_high'
    # Rules fired:
    # 1. Warm & High -> Compressor High
    w1 = min(mu_temp['warm'], mu_hum['high'])
    # 2. Warm & Very High -> Compressor Maximum
    w2 = min(mu_temp['warm'], mu_hum['very_high'])
    # 3. Hot & High -> Compressor Maximum
    w3 = min(mu_temp['hot'], mu_hum['high'])
    # 4. Hot & Very High -> Compressor Maximum
    w4 = min(mu_temp['hot'], mu_hum['very_high'])

    c_high = fuzz.interp_membership(compressor_range, compressor['high'].mf, compressor_range)
    c_max = fuzz.interp_membership(compressor_range, compressor['maximum'].mf, compressor_range)

    # Mamdani implication (min) and aggregation (max)
    term1 = np.fmin(w1, c_high)
    term2 = np.fmin(max(w2, w3, w4), c_max)
    aggregated = np.fmax(term1, term2)

    # Defuzzify with various methods
    defuzz_results = {}
    for m in methods:
        val = fuzz.defuzz(compressor_range, aggregated, m)
        defuzz_results[m] = val

    # Plot defuzzification methods
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(compressor_range, aggregated, 'k-', linewidth=2.5, label="Aggregated Fuzzy Set $\mu_{C}(z)$")
    ax.fill_between(compressor_range, 0, aggregated, color='skyblue', alpha=0.35)

    colors = ['#d95f02', '#7570b3', '#e7298a', '#66a61e', '#e6ab02']
    linestyles = ['-', '--', '-.', ':', '-']

    for i, m in enumerate(methods):
        val = defuzz_results[m]
        val_mf = fuzz.interp_membership(compressor_range, aggregated, val)
        ax.axvline(val, color=colors[i], linestyle=linestyles[i], linewidth=2.2,
                   label=f"{method_names[m]}: {val:.2f}%")
        ax.plot(val, val_mf, 'o', color=colors[i], markersize=8)

    ax.set_title(f"Comparison of Defuzzification Strategies (Operating Point: T = {test_temp}°C, Humidity = {test_hum}%)",
                 fontsize=13, fontweight='bold')
    ax.set_xlabel("Compressor Inverter Output Duty Cycle / Speed (%)", fontweight='bold')
    ax.set_ylabel("Membership Degree", fontweight='bold')
    ax.set_xlim([0, 100])
    ax.set_ylim([0, 1.05])
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper left', framealpha=0.95, fontsize=10)

    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "fig5_defuzzification_comparison.png")
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved: {filepath}")
    return defuzz_results

defuzz_res = compare_defuzzification()

# -----------------------------------------------------------------------------
# 7. GENERATE TEST BENCH RESULTS TABLE
# -----------------------------------------------------------------------------
test_scenarios = [
    {"name": "Chilly Rain", "temp": 14.0, "hum": 90.0},
    {"name": "Pleasant Spring", "temp": 22.0, "hum": 45.0},
    {"name": "Comfort Ideal", "temp": 24.0, "hum": 50.0},
    {"name": "Dry Warm Afternoon", "temp": 30.0, "hum": 25.0},
    {"name": "Muggy Monsoon", "temp": 32.0, "hum": 82.0},
    {"name": "Peak Summer Heatwave", "temp": 42.0, "hum": 35.0},
    {"name": "Sweltering Coastal Heat", "temp": 38.0, "hum": 88.0}
]

print("\n================================================================================")
print("TEST BENCH EVALUATION OF FUZZY AIR CONDITIONER SYSTEM")
print("================================================================================")
print(f"{'Scenario Name':<25} | {'Temp (°C)':<10} | {'Hum (%)':<10} | {'Compressor (%)':<15} | {'Fan (%)':<10}")
print("-" * 80)

table_markdown = []
table_markdown.append("| Scenario Name | Ambient Temp (°C) | Relative Humidity (%) | Compressor Speed (%) | Blower Fan Speed (%) | Cooling Regime |")
table_markdown.append("|:---|:---:|:---:|:---:|:---:|:---|")

for sc in test_scenarios:
    ac_sim.input['temperature'] = sc['temp']
    ac_sim.input['humidity'] = sc['hum']
    ac_sim.compute()
    comp_val = ac_sim.output['compressor']
    fan_val = ac_sim.output['fan']

    if comp_val < 15:
        regime = "Idle / Ventilation Only"
    elif comp_val < 40:
        regime = "Mild Eco Cooling"
    elif comp_val < 70:
        regime = "Moderate Cooling & Dehumidification"
    elif comp_val < 90:
        regime = "High Power Cooling"
    else:
        regime = "Maximum Inverter Boost"

    print(f"{sc['name']:<25} | {sc['temp']:<10.1f} | {sc['hum']:<10.1f} | {comp_val:<15.2f} | {fan_val:<10.2f}")
    table_markdown.append(f"| {sc['name']} | {sc['temp']:.1f}°C | {sc['hum']:.1f}% | {comp_val:.1f}% | {fan_val:.1f}% | {regime} |")

print("================================================================================\n")
with open(os.path.join(OUTPUT_DIR, "test_results.txt"), "w") as f:
    f.write("\n".join(table_markdown))

print("Simulation and visualization generation complete!")
