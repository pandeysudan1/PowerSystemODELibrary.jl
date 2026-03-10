"""
    SwingEquationSMIB — classical swing equation for a single machine infinite bus.

Model
-----
Per-unit equations (IEEE Std 1110):

    dδ/dt  = ω_base · (ω_pu - 1)
    dω/dt  = (p_m - p_e - D·(ω_pu - 1)) / (2H)

where:
  δ      : rotor angle [rad]          — STATE
  ω_pu   : per-unit rotor speed        — STATE
  ω_base : 2π·f₀ [rad/s]
  H      : inertia constant [s]       (typically 3–10 s for hydro)
  D      : damping coefficient [pu]   (includes windage, amortisseur)
  p_m    : mechanical power [pu]      — INPUT from turbine
  p_e    : electrical power [pu]      — INPUT from network

For the SMIB case:
    p_e = (E'·V_∞ / X_d') · sin(δ - δ_∞)

The swing equation is the core of the AGC-SMIB benchmark.

Assumptions
-----------
1. Classical machine model (constant E', no flux dynamics).
2. Network transients are neglected (quasi-steady network).
3. Damping D is linear in speed deviation.
"""

# ──────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────

"""
    SwingParams

| Field    | Unit   | Description                                    |
|----------|--------|------------------------------------------------|
| `H`      | s      | Machine inertia constant                       |
| `D`      | pu     | Damping coefficient                            |
| `ω_base` | rad/s  | Base angular frequency (= 2π·f₀)              |
| `δ0`     | rad    | Initial rotor angle                            |
| `ω0`     | pu     | Initial per-unit speed (= 1.0 at synchronism)  |
"""
Base.@kwdef struct SwingParams
    H      :: Float64 = 6.0              # s   (hydro typical)
    D      :: Float64 = 2.0              # pu
    ω_base :: Float64 = 2π * 50.0        # rad/s  (50 Hz system)
    δ0     :: Float64 = 0.5              # rad (~28.6°)
    ω0     :: Float64 = 1.0              # pu
end

# ──────────────────────────────────────────────
# SMIB network parameters
# ──────────────────────────────────────────────

"""
    SMIBParams

Parameters for the SMIB electrical network.

| Field  | Unit | Description                                    |
|--------|------|------------------------------------------------|
| `E′`   | pu   | Machine internal voltage (constant)            |
| `V_∞`  | pu   | Infinite bus voltage                           |
| `X_d′` | pu   | Direct-axis transient reactance + line         |
| `δ_∞`  | rad  | Infinite bus angle (reference = 0)             |
"""
Base.@kwdef struct SMIBParams
    E′   :: Float64 = 1.05
    V_∞  :: Float64 = 1.00
    X_d′ :: Float64 = 0.30
    δ_∞  :: Float64 = 0.0
end

# ──────────────────────────────────────────────
# Component type
# ──────────────────────────────────────────────

"""
    SwingEquationSMIB <: AbstractGeneratorComponent

Classical single-machine-infinite-bus swing equation model.

States: `[δ, ω_pu]`

Can be used standalone (with external p_m, p_e inputs) or coupled
to the turbine/governor subsystem.

```julia
sw  = SwingEquationSMIB(SwingParams(H=6.0, D=2.0), SMIBParams())
x0  = initialize(sw, (δ=0.5, ω=1.0))
out = smib_electric_power(sw, 0.5)   # → p_e
```
"""
struct SwingEquationSMIB <: AbstractGeneratorComponent
    swing  :: SwingParams
    smib   :: SMIBParams
end

SwingEquationSMIB() = SwingEquationSMIB(SwingParams(), SMIBParams())

# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

states(::SwingEquationSMIB)   = [:δ, :ω_pu]
n_states(::SwingEquationSMIB) = 2

function initialize(sw::SwingEquationSMIB, op)
    δ0 = get(op, :δ,   sw.swing.δ0)
    ω0 = get(op, :ω,   sw.swing.ω0)
    return [Float64(δ0), Float64(ω0)]
end

"""
    dynamics!(dx, x, p, _t, sw::SwingEquationSMIB)

State:  x = [δ, ω_pu]
Input:
- `p.p_m`  : mechanical power [pu]  (from turbine/governor)
- `p.p_e`  : electrical power [pu]  (from network; if absent, uses SMIB formula)
- `p.p_L`  : load disturbance [pu]  (optional, default 0)
"""
function dynamics!(dx, x, p, _t, sw::SwingEquationSMIB)
    sp   = sw.swing
    δ    = x[1]
    ω_pu = x[2]

    p_m = p.p_m
    p_e = hasfield(typeof(p), :p_e) ? p.p_e : smib_electric_power(sw, δ)
    p_L = hasfield(typeof(p), :p_L) ? p.p_L : 0.0

    dx[1] = sp.ω_base * (ω_pu - 1.0)
    dx[2] = (p_m - p_e - p_L - sp.D * (ω_pu - 1.0)) / (2.0 * sp.H)
    return nothing
end

"""
    outputs(x, p, _t, sw::SwingEquationSMIB) → NamedTuple

Returns: `(δ, ω_pu, p_e, Δω)`
"""
function outputs(x, p, _t, sw::SwingEquationSMIB)
    δ    = x[1]
    ω_pu = x[2]
    p_e  = hasfield(typeof(p), :p_e) ? p.p_e : smib_electric_power(sw, δ)
    return (δ=δ, ω_pu=ω_pu, p_e=p_e, Δω=ω_pu - 1.0)
end

# ──────────────────────────────────────────────
# SMIB electrical power formula
# ──────────────────────────────────────────────

"""
    smib_electric_power(sw::SwingEquationSMIB, δ) → p_e [pu]

Classical SMIB power transfer:
    p_e = (E'·V_∞ / X_d') · sin(δ - δ_∞)
"""
function smib_electric_power(sw::SwingEquationSMIB, δ::Real)
    np = sw.smib
    return (np.E′ * np.V_∞ / np.X_d′) * sin(δ - np.δ_∞)
end

"""
    power_transfer_limit(sw::SwingEquationSMIB) → P_max [pu]

Maximum synchronising power:  P_max = E'·V_∞ / X_d'
"""
power_transfer_limit(sw::SwingEquationSMIB) =
    sw.smib.E′ * sw.smib.V_∞ / sw.smib.X_d′

"""
    equilibrium_angle(sw::SwingEquationSMIB, p_m0) → δ_eq [rad]

Steady-state rotor angle for mechanical power p_m0:
    δ_eq = arcsin(p_m0 / P_max) + δ_∞
"""
function equilibrium_angle(sw::SwingEquationSMIB, p_m0::Real)
    P_max = power_transfer_limit(sw)
    ratio = clamp(p_m0 / P_max, -1.0, 1.0)
    return asin(ratio) + sw.smib.δ_∞
end
