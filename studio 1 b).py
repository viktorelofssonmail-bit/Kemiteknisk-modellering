import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ===============================
# Isothermal PFR
# CO2 + 3H2 -> CH3OH + H2O
# CO2 + H2  -> CO + H2O
# Species order:
# [H2, CO2, CH3OH, CO, H2O]
# ===============================

Fi0 = np.array([3*50, 50, 0, 0, 0, 543.15], dtype=float)
Wtot = 50e3

# -------------------------------
# Equilibrium constants
# -------------------------------
def consteq(T):

    Keq_ref = np.array([6.428e-6, 2.493e-2])
    delHr_fit = np.array([-59.032, 38.916]) * 1e3

    R = 8.314
    Tref = 300 + 273.15

    Keq = Keq_ref * np.exp(
        -delHr_fit / R * (1.0 / T - 1.0 / Tref)
    )
    return Keq

# -------------------------------
# Reaction rate expression
# -------------------------------
def r_calc(Pi, T, Keq):

    PH2, PCO2, PCH3OH, PCO, PH2O = Pi

    Tref = 300 + 273.15
    R = 8.314

    kref = np.array([6.9e-4, 1.8e-3])
    Ea = np.array([35.7e3, 54.5e3])

    Kref = np.array([0.76, 0.79])
    delHa = np.array([-12.5e3, -25.9e3])

    k = kref * np.exp(Ea / R * (1.0 / Tref - 1.0 / T))
    K = Kref * np.exp(delHa / R * (1.0 / Tref - 1.0 / T))

    inhib = (1 + K[1] * PCO2 + np.sqrt(K[0] * PH2))**2

    r1 = (k[0] / PH2**2) * (
        PCO2 * PH2**3 - PCH3OH * PH2O / Keq[0]
    ) / inhib

    r2 = (k[1] / PH2**0.5) * (
        PCO2 * PH2 - PCO * PH2O / Keq[1]
    ) / inhib

    return r1, r2


#--------------------------------
# delHr, cpi
#--------------------------------
def thermo_calc(T):
    """
    Calculates reaction enthalpies and component heat capacities
    at temperature T.
    
    Parameters
    ----------
    T : float
        Temperature (K)
    
    Returns
    -------
    delHr : numpy.ndarray
        Reaction enthalpies [R1, R2] (J/mol)
    cpi : numpy.ndarray
        Component heat capacities [H2, CO2, CH3OH, CO, H2O] (J/mol/K)
    """
    
    # -----------------------------
    # Heat capacity polynomials
    # cp = A + B*T + C*T^2 + D*T^3
    # -----------------------------
    
    # H2
    cpA_H2 = 25.399
    cpB_H2 = 2.0178e-2
    cpC_H2 = -3.8549e-5
    cpD_H2 = 3.188e-8
    cp_H2 = cpA_H2 + cpB_H2*T + cpC_H2*T**2 + cpD_H2*T**3

    # CO2
    delHf_CO2 = -393.52  # kJ/mol
    cpA_CO2 = 27.437
    cpB_CO2 = 4.2315e-2
    cpC_CO2 = -1.9555e-5
    cpD_CO2 = 3.9968e-9
    cp_CO2 = cpA_CO2 + cpB_CO2*T + cpC_CO2*T**2 + cpD_CO2*T**3

    # CH3OH
    delHf_CH3OH = -200.7  # kJ/mol
    cpA_CH3OH = 40.046
    cpB_CH3OH = -3.8287e-2
    cpC_CH3OH = 2.4529e-4
    cpD_CH3OH = -2.1679e-7
    cp_CH3OH = cpA_CH3OH + cpB_CH3OH*T + cpC_CH3OH*T**2 + cpD_CH3OH*T**3

    # CO
    delHf_CO = -110.53  # kJ/mol
    cpA_CO = 28.142
    cpB_CO = 0.167e-2
    cpC_CO = 0.537e-5
    cpD_CO = -2.221e-9
    cp_CO = cpA_CO + cpB_CO*T + cpC_CO*T**2 + cpD_CO*T**3

    # H2O
    delHf_H2O = -241.83  # kJ/mol
    cpA_H2O = 33.933
    cpB_H2O = -6.4186e-3
    cpC_H2O = 2.9906e-5
    cpD_H2O = -1.7825e-8
    cp_H2O = cpA_H2O + cpB_H2O*T + cpC_H2O*T**2 + cpD_H2O*T**3

    # Component heat capacities vector
    # Order: H2 CO2 CH3OH CO H2O
    cpi = np.array([cp_H2, cp_CO2, cp_CH3OH, cp_CO, cp_H2O])

    # Reference temperature
    T0 = 298.15  # K

    # ==========================================================
    # Reaction 1: CO2 + 3H2 -> CH3OH + H2O
    # ==========================================================

    delHr0_R1 = delHf_CH3OH + delHf_H2O - delHf_CO2  # kJ/mol

    delcpA_R1 = cpA_CH3OH + cpA_H2O - 3*cpA_H2 - cpA_CO2
    delcpB_R1 = cpB_CH3OH + cpB_H2O - 3*cpB_H2 - cpB_CO2
    delcpC_R1 = cpC_CH3OH + cpC_H2O - 3*cpC_H2 - cpC_CO2
    delcpD_R1 = cpD_CH3OH + cpD_H2O - 3*cpD_H2 - cpD_CO2

    delHr_R1 = (
        delHr0_R1 * 1e3
        - delcpA_R1*(T - T0)
        - (delcpB_R1/2)*(T**2 - T0**2)
        - (delcpC_R1/3)*(T**3 - T0**3)
        - (delcpD_R1/4)*(T**4 - T0**4)
    )

    # ==========================================================
    # Reaction 2: CO2 + H2 -> CO + H2O
    # ==========================================================

    delHr0_R2 = delHf_CO + delHf_H2O - delHf_CO2  # kJ/mol

    delcpA_R2 = cpA_CO + cpA_H2O - cpA_H2 - cpA_CO2
    delcpB_R2 = cpB_CO + cpB_H2O - cpB_H2 - cpB_CO2
    delcpC_R2 = cpC_CO + cpC_H2O - cpC_H2 - cpC_CO2
    delcpD_R2 = cpD_CO + cpD_H2O - cpD_H2 - cpD_CO2

    delHr_R2 = (
        delHr0_R2 * 1e3
        - delcpA_R2*(T - T0)
        - (delcpB_R2/2)*(T**2 - T0**2)
        - (delcpC_R2/3)*(T**3 - T0**3)
        - (delcpD_R2/4)*(T**4 - T0**4)
    )

    return delHr_R1, delHr_R2, cpi


# -------------------------------
# PFR ODE
# -------------------------------
def pfr_ode(W, U):

    Ptot = 50.0
    T = 270 + 273

    Fi = U[:5]
    T = U[5]
    Ft = np.sum(Fi)

    if Ft <= 1e-12:
        return np.zeros(6)

    Pi = Fi / Ft * Ptot



    # Compute equilibrium constants
    Keq = consteq(T)

    # Compute reaction rates
    r1, r2 = r_calc(Pi, T, Keq)

    # compute Heat entalpi
    delHr_R1, delHr_R2, cpi =thermo_calc(T)
    cpj=np.sum(cpi)
    # Material balances
    dFH2_dW    = -3*r1 - r2
    dFCO2_dW   = -r1 - r2
    dFCH3OH_dW =  r1
    dFCO_dW    =  r2
    dFH2O_dW   =  r1 + r2

    # Heat balances

    dT_dW = -((r1*delHr_R1)+(r2*delHr_R2))/(Ft*cpj)


    return np.array([
        dFH2_dW,
        dFCO2_dW,
        dFCH3OH_dW,
        dFCO_dW,
        dFH2O_dW,
        dT_dW
    ])


# -------------------------------
# Solve ODE
# -------------------------------
solution = solve_ivp(
    pfr_ode,
    [0, Wtot],
    Fi0,
    method='BDF'
)

W = solution.t
Fi = solution.y.T

XA = (Fi0[1] - Fi[:,1]) / Fi0[1]

# -------------------------------
# Plotting
# -------------------------------
plt.figure()
plt.plot(W, Fi[:,1])
plt.title('F_CO2')
plt.xlabel('Catalyst mass (kg)')
plt.ylabel('Molar flow (mol/s)')
plt.grid()

plt.figure()
plt.plot(W, Fi[:,2])
plt.title('F_CH3OH')
plt.xlabel('Catalyst mass (kg)')
plt.ylabel('Molar flow (mol/s)')
plt.grid()

plt.figure()
plt.plot(W, Fi[:,3])
plt.title('F_CO')
plt.xlabel('Catalyst mass (kg)')
plt.ylabel('Molar flow (mol/s)')
plt.grid()

plt.figure()
plt.plot(W, XA)
plt.title('CO2 Conversion')
plt.xlabel('Catalyst mass (kg)')
plt.ylabel('X_CO2')
plt.grid()

plt.figure()
plt.plot(W, Fi[:,5])
plt.title('temperature')
plt.xlabel('Catalyst mass (kg)')
plt.ylabel('Temperature (K)')

plt.show()