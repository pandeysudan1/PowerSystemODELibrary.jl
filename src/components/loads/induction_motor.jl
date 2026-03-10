"""
    InductionMotorLoad — 3rd-order induction motor dynamic load model.

Model (Anderson & Fouad §15 / IEEE Std 1110)
--------------------------------------------
States: E′_d, E′_q, slip (s)

    T′0 · dE′_d/dt = -E′_d - (X - X′)·I_q  - s·T′0·E′_q
    T′0 · dE′_q/dt = -E′_q + (X - X′)·I_d  + s·T′0·E′_d + V_s
    2H_m · ds/dt   = T_L(s) - T_e

where T_L is the mechanical load torque (speed-squared characteristic
for fans/pumps, or constant torque for compressors/conveyors).

Stator algebraic (R_s ≈ 0):
    I_d = (V_d - E′_d) / X′     (after stator transient neglect)
    I_q = (V_q - E′_q) / X′

Electrical torque:
    T_e = E′_d·I_d + E′_q·I_q

Mechanical load torque (fan/pump default):
    T_L = T_L0 · (1 - s)²        [torque proportional to speed²]

Assumptions
-----------
1. Constant terminal voltage magnitude V_t = |V_d + jV_q| (input from bus).
2. Stator resistance R_s = 0 (typical approximation).
3. No saturation in the motor iron.
4. Fan/pump torque-speed characteristic; change `load_type` for others.
"""

# ──────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────

"""
    InductionMotorParams

| Field   | Unit | Description                                         |
|---------|------|-----------------------------------------------------|
| `H_m`   | s    | Motor inertia constant                              |
| `X`     | pu   | Stator + magnetising reactance (≈ X_s + X_m)       |
| `X′`    | pu   | Transient reactance                                 |
| `T′0`   | s    | Transient open-circuit time constant                |
| `R_r`   | pu   | Rotor resistance                                    |
| `T_L0`  | pu   | Rated load torque at synchronous speed              |
| `s0`    | pu   | Initial slip (< 0 for motor, convention s = 1-ω_m) |
| `load_type` | -| `:fan`, `:pump`, or `:constant`                     |
"""
Base.@kwdef struct InductionMotorParams
    H_m       :: Float64 = 0.5           # s
    X         :: Float64 = 3.5           # pu
    X′        :: Float64 = 0.17          # pu
    T′0       :: Float64 = 0.10          # s
    R_r       :: Float64 = 0.012         # pu  (rotor resistance, sets rated slip)
    T_L0      :: Float64 = 0.9           # pu  rated torque
    s0        :: Float64 = 0.02          # pu  rated slip
    load_type :: Symbol  = :fan
end

# ──────────────────────────────────────────────
# Component type
# ──────────────────────────────────────────────

"""
    InductionMotorLoad <: AbstractLoadComponent

3rd-order induction motor dynamic load.
States: `[E′_d, E′_q, slip]`

```julia
im  = InductionMotorLoad(InductionMotorParams(H_m=0.5, T_L0=0.8))
x0  = initialize(im, (V_t=1.0, slip=0.02))
```
"""
struct InductionMotorLoad <: AbstractLoadComponent
    params :: InductionMotorParams
end

states(::InductionMotorLoad)   = [:E′_d, :E′_q, :slip]
n_states(::InductionMotorLoad) = 3

"""
    initialize(im, op) → [E′_d0, E′_q0, slip0]

Steady-state initialisation at rated operating point.
`op` should contain `:V_t` (terminal voltage, pu) and optionally `:slip`.
"""
function initialize(im::InductionMotorLoad, op)
    mp   = im.params
    V_t  = get(op, :V_t, 1.0)
    s0   = get(op, :slip, mp.s0)

    # Solve for E′_q from torque balance at the given slip:
    #   T_e = E′_q * I_q  (with E′_d = 0)
    #   I_q = (V_t - E′_q) / X′
    #   T_e = E′_q * (V_t - E′_q) / X′  =  T_L(s0)
    # → E′_q^2 - V_t·E′_q + T_L·X′ = 0
    T_L   = load_torque(mp, s0)
    disc  = V_t^2 - 4.0 * T_L * mp.X′
    if disc >= 0.0
        # Stable (higher) root: ensures I_q > 0
        E′_q0 = (V_t + sqrt(disc)) / 2.0
        # Guard: ensure I_q > 0 (E′_q < V_t)
        E′_q0 = min(E′_q0, 0.99 * V_t)
    else
        # Load exceeds motor capability — initialise at 50% voltage
        E′_q0 = 0.5 * V_t
    end
    E′_d0 = 0.0

    return [Float64(E′_d0), Float64(E′_q0), Float64(s0)]
end

# ──────────────────────────────────────────────
# Load torque characteristic
# ──────────────────────────────────────────────

"""
    load_torque(mp::InductionMotorParams, s) → T_L [pu]

Mechanical load torque as function of slip.
Motor speed: ω_m = 1 - s (pu).
"""
function load_torque(mp::InductionMotorParams, s::Real)
    ω_m = 1.0 - s
    if mp.load_type === :fan || mp.load_type === :pump
        return mp.T_L0 * ω_m^2
    elseif mp.load_type === :constant
        return mp.T_L0
    else
        return mp.T_L0 * ω_m     # linear (default fallback)
    end
end

# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

"""
    dynamics!(dx, x, p, _t, im::InductionMotorLoad)

State: x = [E′_d, E′_q, slip]
Input (from `p`):
- `p.V_d`, `p.V_q` : d- and q-axis terminal voltage components [pu]
  (if only `p.V_t` provided, assumes q-axis alignment: V_q=V_t, V_d=0)
"""
function dynamics!(dx, x, p, _t, im::InductionMotorLoad)
    mp   = im.params
    E′_d = x[1];  E′_q = x[2];  s = x[3]

    # Terminal voltage components
    if hasfield(typeof(p), :V_d)
        V_d, V_q = p.V_d, p.V_q
    else
        V_d, V_q = 0.0, p.V_t
    end

    # Stator currents (R_s = 0)
    I_d = (V_d - E′_d) / mp.X′
    I_q = (V_q - E′_q) / mp.X′

    # Flux dynamics
    dx[1] = (-E′_d - (mp.X - mp.X′) * I_q - s * mp.T′0 * E′_q) / mp.T′0
    dx[2] = (-E′_q + (mp.X - mp.X′) * I_d + s * mp.T′0 * E′_d + V_q) / mp.T′0

    # Electrical torque and slip equation
    T_e   = E′_d * I_d + E′_q * I_q
    T_L   = load_torque(mp, s)
    dx[3] = (T_L - T_e) / (2.0 * mp.H_m)

    return nothing
end

"""
    outputs(x, p, _t, im::InductionMotorLoad) → NamedTuple

Returns electrical power consumption and dynamic state.
"""
function outputs(x, p, _t, im::InductionMotorLoad)
    mp   = im.params
    E′_d = x[1];  E′_q = x[2];  s = x[3]

    V_d  = hasfield(typeof(p), :V_d) ? p.V_d : 0.0
    V_q  = hasfield(typeof(p), :V_t) ? p.V_t : p.V_q
    I_d  = (V_d - E′_d) / mp.X′
    I_q  = (V_q - E′_q) / mp.X′
    T_e  = E′_d * I_d + E′_q * I_q
    P    = V_d * I_d + V_q * I_q
    Q    = V_q * I_d - V_d * I_q
    ω_m  = 1.0 - s

    return (E′_d=E′_d, E′_q=E′_q, slip=s, ω_m=ω_m,
            I_d=I_d, I_q=I_q, T_e=T_e, P=P, Q=Q)
end
