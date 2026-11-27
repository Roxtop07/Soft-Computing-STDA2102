# Soft Computing (EL1) — STDA2102
## Final Project & Module 3 Evolutionary Computing Practical Portfolio

[![Course](https://img.shields.io/badge/Course-STDA2102-blue.svg)](https://jlu.edu.in)
[![Institution](https://img.shields.io/badge/University-Jagran_Lakecity_University-darkgreen.svg)](https://jlu.edu.in)
[![Python](https://img.shields.io/badge/Python-3.9+-yellow.svg)](https://python.org)
[![Library](https://img.shields.io/badge/Libraries-scikit--fuzzy%20%7C%20DEAP%20%7C%20numpy%20%7C%20matplotlib-orange.svg)](#installation)

**Faculty of Science and Technology | Jagran Lakecity University, Bhopal**  
**Course Instructor:** Rahul Khajuria  
**Scheduled Presentation Date:** 30 November 2026 at 10:00 AM  

---

## 📁 Repository Contents

| File / Directory | Description |
|:---|:---|
| [`Final_Project_Intelligent_Air_Conditioner.ipynb`](./Final_Project_Intelligent_Air_Conditioner.ipynb) | **Final Project Interactive Notebook:** Complete Mamdani Fuzzy AC control system with 20 rules, 3D response surfaces, and 24-hr dynamic thermal simulation. |
| [`Module_3_Genetic_Algorithms_Assignment.ipynb`](./Module_3_Genetic_Algorithms_Assignment.ipynb) | **Assignment 2 (Module 3) Notebook:** Complete implementations, step-by-step algorithms, test benches, and convergence plots for all 10 prescribed practicals. |
| [`PROJECT_REPORT.md`](./PROJECT_REPORT.md) | **Complete Academic Project Report:** Comprehensive document with mathematical formulation, psychrometric rule base, defuzzification analysis, and energy evaluation. |
| [`print_report.html`](./print_report.html) | **Print-Ready Project Report:** Styled HTML file for immediate hard-copy printing via any web browser (`Cmd + P` / `Ctrl + P`). |
| [`simulate_fuzzy_ac.py`](./simulate_fuzzy_ac.py) | Standalone Python simulation script for the Fuzzy Air Conditioner. |
| [`figures/`](./figures/) | High-resolution simulation plots (membership functions, 3D control surfaces, dynamic comparison, and defuzzification curves). |

---

## 🧬 Module 3: Genetic Algorithms & Evolutionary Computing (Practicals 1–10)

This assignment covers the full evolutionary computing lifecycle:

| Practical | Title | Method / Implementation | Key Output |
|:---:|:---|:---|:---|
| **1** | Population Encoding Methods | Binary, Real-Valued, Permutation (TSP), Integer/Categorical | Genotype-phenotype mapping |
| **2** | Fitness Function Definition | OneMax, Sphere benchmark, Rastrigin multimodal | Objective evaluation & fitness assignment |
| **3** | Selection Operators | Roulette Wheel (Fitness Proportionate), Tournament ($k=3$), Rank Selection | Selective pressure management |
| **4** | Crossover Operations | Single-Point, Two-Point, Uniform Recombination | Schema mixing without loss of diversity |
| **5** | Mutation Operations | Bit-Flip ($p_m$), Swap, Inversion, Gaussian Perturbation | Stochastic space exploration |
| **6** | Custom Genetic Algorithm | End-to-end generational loop with elitism | Optimized non-linear multimodal function |
| **7** | Convergence Analysis | Best, mean, and worst fitness tracking across 60 generations | Convergence trajectory and diversity plot |
| **8** | Particle Swarm Optimization (PSO) | Swarm velocity update with inertia ($w$), cognitive ($c_1$), social ($c_2$) | Continuous 3D Sphere minimization |
| **9** | Differential Evolution (DE) | DE/rand/1/bin mutation vector and binomial crossover ($CR$) | Fast global convergence |
| **10**| DEAP Optimization System | Toolboxes, creators, `eaSimple`, Hall of Fame, Statistics Logbook | 5D Rastrigin global minimization |

---

## ❄️ Final Project: Intelligent Air Conditioning System Using Fuzzy Logic

### Key Highlights:
- **Architecture:** Multi-Input Multi-Output (MIMO) Mamdani Fuzzy Inference System (FIS).
- **Inputs:** Ambient Temperature ($10^\circ\text{C}$ to $45^\circ\text{C}$) and Relative Humidity ($10\%$ to $100\%$).
- **Outputs:** Inverter Compressor Duty Cycle ($0\%$ to $100\%$) and Indoor Blower Fan Speed ($0\%$ to $100\%$).
- **Rule Base:** 20 psychrometrically tuned rules balancing sensible chilling with latent dehumidification.
- **Defuzzification:** Validated Centroid (Center of Gravity) against Bisector, MOM, SOM, and LOM.
- **Quantitative Finding:** Demonstrates **22.57% net energy savings** and reduces temperature ripple by **90.3%** compared to classical on-off thermostat control over a 24-hour diurnal cycle.

---

## 🚀 Quickstart & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Roxtop07/Soft-Computing-STDA2102.git
cd Soft-Computing-STDA2102
```

### 2. Install Required Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Standalone Simulation
```bash
python3 simulate_fuzzy_ac.py
```

### 4. Launch Jupyter Notebooks
```bash
jupyter notebook Final_Project_Intelligent_Air_Conditioner.ipynb
# or
jupyter notebook Module_3_Genetic_Algorithms_Assignment.ipynb
```

---

## 📚 References
1. S. Rajasekaran, G. A. Vijayalakshmi Pai, *Neural Networks, Fuzzy Logic and Genetic Algorithms: Synthesis and Applications*, PHI Learning Pvt. Ltd., 2003.
2. S. N. Sivanandam, S. N. Deepa, *Principles of Soft Computing*, 3rd Edition, Wiley India, 2018.
3. Timothy J. Ross, *Fuzzy Logic with Engineering Applications*, 4th Edition, John Wiley & Sons, 2016.
4. Melanie Mitchell, *An Introduction to Genetic Algorithms*, MIT Press, 1998.
5. F.-A. Fortin et al., *DEAP: Evolutionary Algorithms Made Easy*, Journal of Machine Learning Research (JMLR), 2012.
