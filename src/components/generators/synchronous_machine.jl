"""
    SynchronousMachine4th — 4th-order (2-axis) synchronous machine model.

Model (Anderson & Fouad / Kundur §5.3)
---------------------------------------
States: δ, ω_pu, E′q, E′d

    dδ/dt   = ω_base·(ω_pu - 1)
    dω/dt   = (T_m - T_e - D·(ω_pu-1)) / (2H)
    dE′q/dt = (E_fd - E′q - (X_d - X′_d)·I_d) / T′d0
    dE′d/dt = (-E′d + (X_q - X′_q)·I_q) / T′q0

Algebraic (stator, quasi-steady):
    V_d = -R_s·I_d - X′_q·I_q  + E′d   (not used if R_s≈0)
    V_q = -R_s·I_q + X′_d·I_d  + E′q
    T_e = E′d·I_d + E′q·I_q + (X′_d - X′_q)·I_d·I_q

For the SMIB case, (I_d, I_q) are derived from (δ, V_∞) via:
    I_q =  (E′q - V_∞·cos(δ)) / X′_d   (approximate, R_s=0)
    I_d = -(E′d - V_∞·sin(δ)) / X′_q

Assumptions
-----------
1. Stator resistance R_s = 0 (typical for large machines).
2. Constant mechanical torque input T_m (governor sets this externally).
3. Network represented by infinite bus at angle 0.
"""

# ──────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────

"""
    SynMachine4Params

4th-order synchronous machine parameters.

| Field   | Unit  | Description                                   |
|---------|-------|-----------------------------------------------|
| `H`     | s     | Inertia constant                              |
| `D`     | pu    | Damping coefficient                           |
| `X_d`   | pu    | d-axis synchronous reactance                  |
| `X_q`   | pu    | q-axis synchronous reactance                  |
| `X′_d`  | pu    | d-axis transient reactance                    |
| `X′_q`  | pu    | q-axis transient reactance                    |
| `T′d0`  | s     | d-axis open-circuit transient time constant   |
| `T′q0`  | s     | q-axis open-circuit transient time constant   |
| `R_s`   | pu    | Stator resistance (≈ 0)                       |
| `ω_base`| rad/s | Base frequency                                |
"""
Base.@kwdef struct SynMachine4Params
    H      :: Float64 = 6.0
    D      :: Float64 = 2.0
    X_d    :: Float64 = 1.05
    X_q    :: Float64 = 0.66
    X′_d   :: Float64 = 0.28
    X′_q   :: Float64 = 0.40
    T′d0   :: Float64 = 7.0    # s
    T′q0   :: Float64 = 0.75   # s
    R_s    :: Float64 = 0.003
    ω_base :: Float64 = 2π * 50.0
    V_∞    :: Float64 = 1.0    # infinite bus voltage (pu)
    X_e    :: Float64 = 0.05   # external / line reactance
end

# ──────────────────────────────────────────────
# Component type
# ──────────────────────────────────────────────

"""
    SynchronousMachine4th <: AbstractGeneratorComponent

4th-order two-axis synchronous machine model.
States: `[δ, ω_pu, E′q, E′d]`.

```julia
sm  = SynchronousMachine4th(SynMachine4Params())
x0  = initialize(sm, (δ=0.5, ω=1.0, E′q=1.0, E′d=0.0))
```
"""
struct SynchronousMachine4th <: AbstractGeneratorComponent
    params :: SynMachine4Params
end

states(::SynchronousMachine4th)   = [:δ, :ω_pu, :E′q, :E′d]
n_states(::SynchronousMachine4th) = 4

function initialize(sm::SynchronousMachine4th, op)
    δ0   = get(op, :δ,   0.5)
    ω0   = get(op, :ω,   1.0)
    E′q0 = get(op, :E′q, 1.0)
    E′d0 = get(op, :E′d, 0.0)
    return [Float64(δ0), Float64(ω0), Float64(E′q0), Float64(E′d0)]
end

"""
    dynamics!(dx, x, p, _t, sm::SynchronousMachine4th)

Inputs via `p`:
- `p.T_m`   : mechanical torque [pu]
- `p.E_fd`  : field voltage [pu]  (from AVR or constant excitation)
"""
function dynamics!(dx, x, p, _t, sm::SynchronousMachine4th)
    mp   = sm.params
    δ    = x[1];  ω_pu = x[2]
    E′q  = x[3];  E′d  = x[4]

    # Stator currents (R_s = 0, SMIB)
    X′d_tot = mp.X′_d + mp.X_e
    X′q_tot = mp.X′_q + mp.X_e
    I_q = (E′q - mp.V_∞ * cos(δ)) / X′d_tot
    I_d = (mp.V_∞ * sin(δ) - E′d)  / X′q_tot

    # Electrical torque
    T_e = E′q * I_q + E′d * I_d + (mp.X′_d - mp.X′_q) * I_d * I_q

    T_m  = p.T_m
    E_fd = p.E_fd

    dx[1] = mp.ω_base * (ω_pu - 1.0)
    dx[2] = (T_m - T_e - mp.D * (ω_pu - 1.0)) / (2.0 * mp.H)
    dx[3] = (E_fd - E′q - (mp.X_d - mp.X′_d) * I_d) / mp.T′d0
    dx[4] = (-E′d + (mp.X_q - mp.X′_q) * I_q)        / mp.T′q0
    return nothing
end

"""
    outputs(x, p, _t, sm::SynchronousMachine4th) → NamedTuple
"""
function outputs(x, p, _t, sm::SynchronousMachine4th)
    mp   = sm.params
    δ    = x[1];  ω_pu = x[2]
    E′q  = x[3];  E′d  = x[4]

    X′d_tot = mp.X′_d + mp.X_e
    X′q_tot = mp.X′_q + mp.X_e
    I_q = (E′q - mp.V_∞ * cos(δ)) / X′d_tot
    I_d = (mp.V_∞ * sin(δ) - E′d)  / X′q_tot
    T_e = E′q * I_q + E′d * I_d + (mp.X′_d - mp.X′_q) * I_d * I_q
    V_t = sqrt((E′q - mp.X′_d * I_d)^2 + (E′d + mp.X′_q * I_q)^2)

    return (δ=δ, ω_pu=ω_pu, E′q=E′q, E′d=E′d,
            I_d=I_d, I_q=I_q, T_e=T_e, V_t=V_t,
            T_m=p.T_m, E_fd=p.E_fd)
end

# ──────────────────────────────────────────────
# 6th-order extension (adds sub-transient fluxes)
# ──────────────────────────────────────────────

"""
    SynMachine6Params

6th-order (sub-transient) synchronous machine parameters.
Extends `SynMachine4Params` with sub-transient reactances and time constants.
"""
Base.@kwdef struct SynMachine6Params
    H       :: Float64 = 6.0
    D       :: Float64 = 2.0
    X_d     :: Float64 = 1.05
    X_q     :: Float64 = 0.66
    X′_d    :: Float64 = 0.28
    X′_q    :: Float64 = 0.40
    X′′_d   :: Float64 = 0.20
    X′′_q   :: Float64 = 0.20
    T′d0    :: Float64 = 7.0
    T′q0    :: Float64 = 0.75
    T′′d0   :: Float64 = 0.05
    T′′q0   :: Float64 = 0.04
    R_s     :: Float64 = 0.003
    ω_base  :: Float64 = 2π * 50.0
    V_∞     :: Float64 = 1.0
    X_e     :: Float64 = 0.05
end

"""
    SynchronousMachine6th <: AbstractGeneratorComponent

6th-order sub-transient synchronous machine.
States: `[δ, ω_pu, E′q, E′d, E′′q, E′′d]`.

Adds sub-transient flux equations:
    dE′′q/dt = (E′q - E′′q + (X′_d - X′′_d)·I_d) / T′′d0
    dE′′d/dt = (E′d - E′′d - (X′_q - X′′_q)·I_q) / T′′q0
"""
struct SynchronousMachine6th <: AbstractGeneratorComponent
    params :: SynMachine6Params
end

states(::SynchronousMachine6th)   = [:δ, :ω_pu, :E′q, :E′d, :E′′q, :E′′d]
n_states(::SynchronousMachine6th) = 6

function initialize(sm::SynchronousMachine6th, op)
    return [get(op, :δ,    0.5),
            get(op, :ω,    1.0),
            get(op, :E′q,  1.0),
            get(op, :E′d,  0.0),
            get(op, :E′′q, 1.0),
            get(op, :E′′d, 0.0)] .|> Float64
end

function dynamics!(dx, x, p, _t, sm::SynchronousMachine6th)
    mp = sm.params
    δ=x[1]; ω_pu=x[2]; E′q=x[3]; E′d=x[4]; E′′q=x[5]; E′′d=x[6]

    X′d_tot = mp.X′_d + mp.X_e
    X′q_tot = mp.X′_q + mp.X_e
    I_q = (E′q - mp.V_∞ * cos(δ)) / X′d_tot
    I_d = (mp.V_∞ * sin(δ) - E′d)  / X′q_tot
    T_e = E′′q * I_q + E′′d * I_d

    dx[1] = mp.ω_base * (ω_pu - 1.0)
    dx[2] = (p.T_m - T_e - mp.D * (ω_pu - 1.0)) / (2.0 * mp.H)
    dx[3] = (p.E_fd - E′q - (mp.X_d  - mp.X′_d)  * I_d) / mp.T′d0
    dx[4] = (-E′d           + (mp.X_q  - mp.X′_q)  * I_q) / mp.T′q0
    dx[5] = (E′q  - E′′q   + (mp.X′_d - mp.X′′_d) * I_d) / mp.T′′d0
    dx[6] = (E′d  - E′′d   - (mp.X′_q - mp.X′′_q) * I_q) / mp.T′′q0
    return nothing
end

function outputs(x, p, _t, sm::SynchronousMachine6th)
    mp = sm.params
    δ=x[1]; ω_pu=x[2]; E′q=x[3]; E′d=x[4]; E′′q=x[5]; E′′d=x[6]
    X′d_tot = mp.X′_d + mp.X_e
    X′q_tot = mp.X′_q + mp.X_e
    I_q = (E′q - mp.V_∞ * cos(δ)) / X′d_tot
    I_d = (mp.V_∞ * sin(δ) - E′d)  / X′q_tot
    T_e = E′′q * I_q + E′′d * I_d
    return (δ=δ, ω_pu=ω_pu, E′q=E′q, E′d=E′d, E′′q=E′′q, E′′d=E′′d,
            I_d=I_d, I_q=I_q, T_e=T_e, T_m=p.T_m)
end
