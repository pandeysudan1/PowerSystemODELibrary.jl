# Mathematical Model Reference

This document provides the governing equations, assumptions, and parameter
definitions for every component implemented in `PowerSystemODELibrary.jl`.

---

## 1. Hydropower Components

### 1.1 Reservoir Mass Balance (`ReservoirMassBalance`)

**States:** `h_r` — water level [m]

$$A_r \frac{dh_r}{dt} = Q_{in}(t) - Q_{out}$$

**Assumptions:**
- Uniform, well-mixed reservoir (no spatial gradients).
- $Q_{in}(t)$ is a deterministic time function (rain/river inflow).
- Intake head losses neglected (accounted via `h_tail` offset).

**Output:** $H_{net} = h_r - h_{tail}$ (net head to penstock, [m])

---

### 1.2 Rigid Penstock (`RigidPenstock`)

**States:** `q` — normalised flow [pu]

Momentum equation for an incompressible, rigid water column, normalised
by rated head $H_r$ and rated flow $Q_r$:

$$T_w \frac{dq}{dt} = h_{res} - h_{turb} - r_f \, q \, |q|$$

where $T_w = \dfrac{L\,Q_r}{g\,A\,H_r}$ is the **water-starting time** [s].

**Assumptions:**
- No water-hammer (elastic waves neglected). Valid for $T_w \lesssim 2\,\text{s}$.
- Constant cross-section $A$ along length $L$.
- Darcy–Weisbach turbulent friction loss $\propto q^2$.

---

### 1.3 Surge Tank (`SurgeTank`)

**States:** `z_s` (level, pu), `q_t` (tunnel flow, pu)

$$\frac{A_s H_r}{Q_r}\frac{dz}{dt} = q_t - q_p$$

$$T_t \frac{dq_t}{dt} = h_{res} - z - r_t \, q_t \, |q_t|$$

where $T_s = A_s H_r / Q_r$ is the surge-tank level time constant (20–60 s)
and $T_t$ is the tunnel water-starting time.

**Assumptions:** Cylindrical tank, open top (no air cushion), lumped model.

---

### 1.4 Francis Hill-Chart Turbine (`FrancisHillChart`)

**Algebraic component (no states).**

Reduced (unit) variables per IEC 60193:

$$n_{11} = \frac{n \cdot D}{\sqrt{H}} \quad [\text{rpm}\cdot\text{m}^{1/2}]$$
$$Q_{11} = \frac{Q}{D^2 \sqrt{H}} \quad [\text{m}^{1/2}]$$

Mechanical power:

$$p_m = q \cdot h_n \cdot \eta(n_{11}, Q_{11})$$

where $\eta$ is bilinearly interpolated from the `HillChartTable` over the
$(n_{11}, Q_{11})$ grid.

---

### 1.5 Reduced-Order Francis Turbine (`ReducedOrderFrancisTurbine`)

**States:** `q_n` — normalised turbine flow [pu]

$$T_w \frac{dq_n}{dt} = g - q_n$$

$$h_n = \max(\varepsilon_h,\; 1 - K_{head}\,q_n^2)$$

$$p_m = q_n \cdot h_n \cdot \eta(q_n, \omega_{pu}, g, h_n, p_n)$$

The head characteristic $h_n$ approximates the penstock-turbine coupling.
$K_{head} \approx 0.28$ for a typical Francis runner.

**Swappable $\eta$:** `PolyEtaSurrogate`, `HillChartTable`, `EfficiencyCurve`,
or any callable `f(q, ω, g, h) → η`.

---

### 1.6 Hydro Governor with Droop/PI (`HydroGovernorDroopPI`)

**States:** `g` (gate, pu), `ξ` (integral error, pu·s)

$$g_{ref} = \text{clamp}\!\left(g_0 - \frac{\Delta\omega}{R} + K_i \xi,\; g_{min},\; g_{max}\right)$$

$$\frac{dg}{dt} = \frac{g_{ref} - g}{T_{servo}}$$

$$\frac{d\xi}{dt} = \begin{cases} 0 & \text{(anti-windup: gate saturated against } \Delta\omega\text{)} \\ -\Delta\omega & \text{otherwise} \end{cases}$$

**Anti-windup rule (clamped integrator):**
Freeze $\xi$ when $g = g_{max}$ and $\Delta\omega < 0$, or $g = g_{min}$ and $\Delta\omega > 0$.

---

## 2. Synchronous Generator Components

### 2.1 Classical Swing Equation / SMIB (`SwingEquationSMIB`)

**States:** `δ` (rotor angle, rad), `ω_pu` (per-unit speed)

$$\frac{d\delta}{dt} = \omega_{base}(\omega_{pu} - 1)$$

$$\frac{d\omega_{pu}}{dt} = \frac{p_m - p_e - D(\omega_{pu}-1)}{2H}$$

SMIB electrical power (classical model, $R_s = 0$):

$$p_e = \frac{E' V_\infty}{X'_d}\sin(\delta - \delta_\infty)$$

**Assumptions:** Constant internal voltage $E'$, quasi-steady network.

---

### 2.2 4th-Order Synchronous Machine (`SynchronousMachine4th`)

**States:** `δ`, `ω_pu`, `E′q`, `E′d`

$$\frac{dE'_q}{dt} = \frac{E_{fd} - E'_q - (X_d - X'_d)I_d}{T'_{d0}}$$

$$\frac{dE'_d}{dt} = \frac{-E'_d + (X_q - X'_q)I_q}{T'_{q0}}$$

Stator algebraic (SMIB, $R_s \approx 0$):

$$I_q = \frac{E'_q - V_\infty\cos\delta}{X'_d + X_e}, \qquad I_d = \frac{V_\infty\sin\delta - E'_d}{X'_q + X_e}$$

Electrical torque: $T_e = E'_q I_q + E'_d I_d + (X'_d - X'_q) I_d I_q$

---

### 2.3 6th-Order Synchronous Machine (`SynchronousMachine6th`)

Extends the 4th-order model with sub-transient flux linkage states `E″q`, `E″d`:

$$\frac{dE''_q}{dt} = \frac{E'_q - E''_q + (X'_d - X''_d)I_d}{T''_{d0}}$$

$$\frac{dE''_d}{dt} = \frac{E'_d - E''_d - (X'_q - X''_q)I_q}{T''_{q0}}$$

Electrical torque uses sub-transient EMFs: $T_e = E''_q I_q + E''_d I_d$

---

### 2.4 AVR — IEEE Type-1 DC Exciter (`AutomaticVoltageRegulator`)

**States:** `V_f` (transducer), `V_R` (amplifier), `E_fd` (field voltage)

$$T_R \frac{dV_f}{dt} = V_t - V_f$$

$$T_A \frac{dV_R}{dt} = K_A(V_{ref} + V_{PSS} - V_f) - V_R \quad [V_{Rmin} \le V_R \le V_{Rmax}]$$

$$T_E \frac{dE_{fd}}{dt} = V_R - (K_E + S_E(E_{fd}))E_{fd}$$

Saturation: $S_E(E_{fd}) = A_{sat}\,e^{B_{sat}|E_{fd}|}$

---

### 2.5 PSS — IEEE PSS1A (`PowerSystemStabilizer`)

**States:** `x1_pss` (washout), `x2_pss` (lead-lag)

$$T_w \frac{dx_1}{dt} = K_{PSS}\,\Delta\omega - x_1$$

$$T_2 \frac{dx_2}{dt} = \left(1 - \frac{T_1}{T_2}\right)\underbrace{(x_1 + K_{PSS}\Delta\omega)}_{u_1} - x_2$$

$$V_{PSS} = \text{clamp}\!\left(x_2 + \frac{T_1}{T_2}u_1,\; -V_{lim},\; V_{lim}\right)$$

---

## 3. Load Models

### 3.1 ZIP Load (`ZIPLoad`)

**Algebraic (no states).**

$$P = P_0\left[a_Z\!\left(\frac{V}{V_0}\right)^2 + a_I\frac{V}{V_0} + a_P\right]\!(1 + K_{pf}\Delta f)$$

$$Q = Q_0\left[b_Z\!\left(\frac{V}{V_0}\right)^2 + b_I\frac{V}{V_0} + b_P\right]\!(1 + K_{qf}\Delta f)$$

Constraints: $a_Z + a_I + a_P = 1$, $b_Z + b_I + b_P = 1$.

---

### 3.2 Induction Motor (`InductionMotorLoad`)

**States:** `E′d`, `E′q`, `slip`

$$T'_0 \frac{dE'_d}{dt} = -E'_d - (X-X')I_q - s\,T'_0\,E'_q$$

$$T'_0 \frac{dE'_q}{dt} = -E'_q + (X-X')I_d + s\,T'_0\,E'_d + V_q$$

$$2H_m\frac{ds}{dt} = T_L(s) - T_e, \qquad T_e = E'_d I_d + E'_q I_q$$

Load torque characteristics:
- Fan/pump: $T_L = T_{L0}(1-s)^2$
- Constant: $T_L = T_{L0}$

---

## 4. Frequency Control Components

### 4.1 Single-Area Frequency Model (`SingleAreaFrequencyModel`)

**States:** `Δω`, `ΔP_gov`, `ΔP_m`

$$M\frac{d\Delta\omega}{dt} = \Delta P_m - \Delta P_L - D\Delta\omega$$

$$T_g\frac{d\Delta P_{gov}}{dt} = -\frac{\Delta\omega}{R} + \Delta P_{ref} - \Delta P_{gov}$$

$$T_{ch}\frac{d\Delta P_m}{dt} = \Delta P_{gov} - \Delta P_m$$

---

### 4.2 Two-Area LFC/AGC (`TwoAreaLFC`)

**States:** `[Δω₁, ΔP_g1, ΔP_m1, Δω₂, ΔP_g2, ΔP_m2, ΔP_tie, ξ₁, ξ₂]`

Area-control error (ACE):

$$ACE_1 = B_1 \Delta\omega_1 + \Delta P_{tie}, \qquad ACE_2 = B_2\Delta\omega_2 - \Delta P_{tie}$$

Tie-line:

$$\frac{d\Delta P_{tie}}{dt} = 2\pi T_{12}(\Delta\omega_1 - \Delta\omega_2)$$

AGC correction: $\Delta P_{ref,i} = -K_{I,i}\xi_i$, where $\dot\xi_i = ACE_i$.

---

### 4.3 Virtual Inertia Inverter (`VirtualInertiaInverter`)

**States:** `ω_v` (virtual rotor), `ω_f` (filtered grid frequency)

$$T_f \frac{d\omega_f}{dt} = \omega_{grid} - \omega_f$$

$$M_v \frac{d\omega_v}{dt} = P_{inj} - D_v(\omega_v - 1)$$

$$P_{inj} = \text{clamp}(P_0 + D_v(1 - \omega_f),\; 0,\; P_{max})$$

---

### 4.4 Battery FFR (`BatteryFFR`)

**States:** `ω_f` (filtered frequency), `P_bess` (converter output)

$$T_f \frac{d\omega_f}{dt} = \omega_{grid} - \omega_f$$

$$T_{bess}\frac{dP_{bess}}{dt} = P_{cmd} - P_{bess}$$

$$P_{cmd} = \text{clamp}\!\left(P_{sched} + K_f \cdot \text{db}(\Delta\omega),\; 0,\; f_{SoC} P_{max}\right)$$

where $\text{db}(\cdot)$ is the deadband function and
$f_{SoC} = \text{clamp}\!\left(\frac{SoC - SoC_{min}}{1 - SoC_{min}}, 0, 1\right)$.

---

## 5. AGC-SMIB Benchmark (`AGCSMIBBenchmark`)

**States:** `[ω_pu, q_n, g, ξ]`

$$M\frac{d\omega}{dt} = p_m - p_L - D(\omega_{pu}-1)$$

$$\frac{dq_n}{dt} = \frac{g - q_n}{T_w}$$

$$\frac{dg}{dt} = \frac{g_{ref} - g}{T_{servo}}$$

$$\frac{d\xi}{dt} = \begin{cases}0 & \text{(anti-windup)}\\ -(\omega_{pu}-1) & \text{otherwise}\end{cases}$$

$$g_{ref} = \text{clamp}\!\left(g_0 - \frac{\omega_{pu}-1}{R} + K_i\xi,\; g_{min},\; g_{max}\right)$$

$$h_n = \max(\varepsilon_h,\; 1 - K_{head}\,q_n^2), \qquad p_m = q_n\,h_n\,\eta$$

---

## 6. Surrogate / ML Components

### 6.1 `PolyEtaSurrogate`

$$\eta(q,\omega) \approx \eta_{bep} - c_2(q - q_{bep})^2 - c_3(\omega_{pu}-1)^2$$

Clamped to $[0.1, 1.0]$.

### 6.2 `EtaMLSurrogate`

Thin wrapper: any callable `f(q, ω, g, h) → η` becomes a valid efficiency
model for all turbine components.

### 6.3 `NeuralODEComponent`

$$\dot{x} = \mathcal{N}(x;\,\theta)$$

where $\mathcal{N}$ is any Julia callable (Flux.Chain, Lux, function, etc.)
with learned parameters $\theta$ stored in `p_ml`.

### 6.4 `PISSurrogateComponent`

$$\dot{x} = \mathcal{N}(x;\,\theta) + \alpha \cdot r_{phys}(x,p,t)$$

where $r_{phys}$ is a physics-residual correction ensuring conservation
constraints are not grossly violated.
