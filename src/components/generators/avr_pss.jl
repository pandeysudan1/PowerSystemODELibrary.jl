"""
    avr_pss.jl — Automatic Voltage Regulator (Type I) and Power System Stabilizer.

AVR Model (IEEE Type-1 / Exciter Type DC1A simplified)
-------------------------------------------------------
States: E_fd, V_R   (field voltage, voltage regulator output)

    T_R · dV_f/dt = V_t - V_f              (terminal voltage filter)
    T_A · dV_R/dt = K_A·(V_ref + V_PSS - V_f) - V_R  (amplifier)
    T_E · dE_fd/dt = V_R - (K_E + S_E(E_fd))·E_fd     (exciter)

Saturation S_E is approximated as S_E(E_fd) = A·exp(B·E_fd).
Limits: V_Rmin ≤ V_R ≤ V_Rmax, E_fdmin ≤ E_fd ≤ E_fdmax.

PSS Model (lead-lag type, IEEE PSS1A)
--------------------------------------
States: x1_pss, x2_pss   (washout + lead-lag)

Input: ω_pu (speed signal)

    T_w · dx1/dt = K_PSS·(ω_pu - 1) - x1       (washout)
    T2  · dx2/dt = (1-T1/T2)·(x1 + K_PSS·(ω_pu-1)) - x2  (lead-lag)
    V_PSS = clamp(x2 + (T1/T2)·(x1 + ...), -V_lim, V_lim)

Assumptions
-----------
1. Single lead-lag stage (extend to two stages by chaining).
2. Machine terminal voltage V_t is an input (from machine model).
3. Simplified exciter saturation with two-point fit.
"""

# ──────────────────────────────────────────────
# AVR parameters
# ──────────────────────────────────────────────

"""
    AVRParams (IEEE Type-1 DC exciter, simplified)

| Field     | Unit | Description                                    |
|-----------|------|------------------------------------------------|
| `K_A`     | pu   | Amplifier gain (20–400)                        |
| `T_A`     | s    | Amplifier time constant (0.02–0.1)             |
| `T_E`     | s    | Exciter time constant (0.5–1.5)                |
| `T_R`     | s    | Voltage transducer time constant (0.01–0.05)   |
| `K_E`     | pu   | Exciter constant (0–1)                         |
| `V_Rmax`  | pu   | Max regulator output                           |
| `V_Rmin`  | pu   | Min regulator output                           |
| `E_fdmax` | pu   | Max field voltage                              |
| `E_fdmin` | pu   | Min field voltage                              |
| `A_sat`   | pu   | Saturation coefficient A                       |
| `B_sat`   | pu   | Saturation coefficient B                       |
| `V_ref`   | pu   | Voltage reference setpoint                     |
"""
Base.@kwdef struct AVRParams
    K_A     :: Float64 = 200.0
    T_A     :: Float64 = 0.05
    T_E     :: Float64 = 0.80
    T_R     :: Float64 = 0.02
    K_E     :: Float64 = 1.0
    V_Rmax  :: Float64 = 5.0
    V_Rmin  :: Float64 = -5.0
    E_fdmax :: Float64 = 6.0
    E_fdmin :: Float64 = -6.0
    A_sat   :: Float64 = 0.0039
    B_sat   :: Float64 = 1.555
    V_ref   :: Float64 = 1.0
end

# ──────────────────────────────────────────────
# AVR component
# ──────────────────────────────────────────────

"""
    AutomaticVoltageRegulator <: AbstractControllerComponent

IEEE Type-1 AVR with exciter saturation and output limits.
States: `[V_f, V_R, E_fd]`
"""
struct AutomaticVoltageRegulator <: AbstractControllerComponent
    params :: AVRParams
end

states(::AutomaticVoltageRegulator)   = [:V_f, :V_R, :E_fd]
n_states(::AutomaticVoltageRegulator) = 3

function initialize(avr::AutomaticVoltageRegulator, op)
    V_t0  = get(op, :V_t,  avr.params.V_ref)
    E_fd0 = get(op, :E_fd, 1.0)
    V_R0  = (avr.params.K_E + _sat(avr.params, E_fd0)) * E_fd0
    return [Float64(V_t0), Float64(V_R0), Float64(E_fd0)]
end

_sat(p::AVRParams, E) = p.A_sat * exp(p.B_sat * abs(E))

"""
    dynamics!(dx, x, p, _t, avr::AutomaticVoltageRegulator)

Inputs via `p`:
- `p.V_t`    : terminal voltage [pu]
- `p.V_PSS`  : PSS output [pu]  (0 if no PSS)
"""
function dynamics!(dx, x, p, _t, avr::AutomaticVoltageRegulator)
    ap    = avr.params
    V_f   = x[1];  V_R = x[2];  E_fd = x[3]
    V_t   = p.V_t
    V_PSS = hasfield(typeof(p), :V_PSS) ? p.V_PSS : 0.0

    # Transducer
    dx[1] = (V_t - V_f) / ap.T_R

    # Amplifier with anti-windup clamping
    V_R_demand = ap.K_A * (ap.V_ref + V_PSS - V_f)
    V_R_cmd    = clamp(V_R_demand, ap.V_Rmin, ap.V_Rmax)
    dx[2]      = (V_R_cmd - V_R) / ap.T_A

    # Exciter
    E_fd_eff = clamp(E_fd, ap.E_fdmin, ap.E_fdmax)
    dx[3]    = (V_R - (ap.K_E + _sat(ap, E_fd_eff)) * E_fd_eff) / ap.T_E

    return nothing
end

function outputs(x, _p, _t, ::AutomaticVoltageRegulator)
    return (V_f=x[1], V_R=x[2], E_fd=x[3])
end

# ──────────────────────────────────────────────
# PSS parameters
# ──────────────────────────────────────────────

"""
    PSSParams (IEEE PSS1A — speed-input, single lead-lag)

| Field   | Unit | Description                               |
|---------|------|-------------------------------------------|
| `K_PSS` | pu   | Stabilizer gain (1–50)                    |
| `T_w`   | s    | Washout time constant (5–20 s)            |
| `T1`    | s    | Lead time constant (0.05–0.5)             |
| `T2`    | s    | Lag time constant (0.01–0.1)              |
| `V_lim` | pu   | PSS output limit (0.05–0.15)              |
"""
Base.@kwdef struct PSSParams
    K_PSS :: Float64 = 10.0
    T_w   :: Float64 = 10.0
    T1    :: Float64 = 0.15
    T2    :: Float64 = 0.05
    V_lim :: Float64 = 0.10
end

# ──────────────────────────────────────────────
# PSS component
# ──────────────────────────────────────────────

"""
    PowerSystemStabilizer <: AbstractControllerComponent

IEEE PSS1A — speed-input washout + single lead-lag.
States: `[x1_pss, x2_pss]`
"""
struct PowerSystemStabilizer <: AbstractControllerComponent
    params :: PSSParams
end

states(::PowerSystemStabilizer)   = [:x1_pss, :x2_pss]
n_states(::PowerSystemStabilizer) = 2

initialize(::PowerSystemStabilizer, _op) = [0.0, 0.0]

"""
    dynamics!(dx, x, p, _t, pss::PowerSystemStabilizer)

Input: `p.ω_pu` — per-unit speed signal.
"""
function dynamics!(dx, x, p, _t, pss::PowerSystemStabilizer)
    pp   = pss.params
    x1   = x[1];  x2 = x[2]
    Δω   = p.ω_pu - 1.0

    # Washout filter: T_w·dx1/dt + x1 = K_PSS·T_w·dΔω/dt  ≈  K_PSS·Δω - x1/T_w
    dx[1] = (pp.K_PSS * Δω - x1) / pp.T_w

    # Lead-lag: (1 + T1·s)/(1 + T2·s) realised as state x2
    u1    = x1 + pp.K_PSS * Δω
    dx[2] = ((1.0 - pp.T1 / pp.T2) * u1 - x2) / pp.T2

    return nothing
end

"""
    outputs(x, p, _t, pss::PowerSystemStabilizer) → (V_PSS, x1_pss, x2_pss)
"""
function outputs(x, p, _t, pss::PowerSystemStabilizer)
    pp  = pss.params
    x1  = x[1];  x2 = x[2]
    Δω  = p.ω_pu - 1.0
    u1  = x1 + pp.K_PSS * Δω
    V_PSS_raw = x2 + (pp.T1 / pp.T2) * u1
    V_PSS     = clamp(V_PSS_raw, -pp.V_lim, pp.V_lim)
    return (V_PSS=V_PSS, x1_pss=x1, x2_pss=x2)
end
