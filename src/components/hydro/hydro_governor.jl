"""
    HydroGovernorDroopPI — hydro governor with droop, PI integral, and anti-windup.

Model (AGC-SMIB benchmark)
--------------------------
States:  g   (gate position, pu)
         ξ   (integral error, pu·s)

Equations:
    g_ref = clamp(g0 - (ω_pu - 1)/R + K_i·ξ,  g_min, g_max)
    dg/dt = (g_ref - g) / T_servo
    dξ/dt = -(ω_pu - 1)    with anti-windup

Anti-windup rule: freeze ξ integration when:
  - g is saturated at g_max AND (ω_pu - 1) < 0  (gate trying to open more)
  - g is saturated at g_min AND (ω_pu - 1) > 0  (gate trying to close more)

Parameters follow IEEE Std 1207 / Kundur §15.4 notation:
  R        : permanent droop (pu/pu), typically 0.04–0.06
  K_i      : integral gain (1/s), typically 0.3–2.0
  T_servo  : servo time constant (s), typically 0.1–0.5 s
  g_min    : minimum gate (pu), typically 0.05
  g_max    : maximum gate (pu), 1.0
"""

# ──────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────

"""
    HydroGovernorParams

| Field     | Unit  | Description                                      |
|-----------|-------|--------------------------------------------------|
| `R`       | pu/pu | Permanent droop                                  |
| `K_i`     | 1/s   | Integral gain                                    |
| `T_servo` | s     | Servomotor / gate actuator time constant         |
| `g0`      | pu    | Initial (reference) gate at operating point      |
| `g_min`   | pu    | Minimum gate position                            |
| `g_max`   | pu    | Maximum gate position                            |
| `ξ0`      | pu·s  | Initial integrator state                         |
"""
Base.@kwdef struct HydroGovernorParams
    R       :: Float64 = 0.05   # 5 % droop
    K_i     :: Float64 = 0.5    # 1/s
    T_servo :: Float64 = 0.2    # s
    g0      :: Float64 = 0.9    # pu initial gate
    g_min   :: Float64 = 0.05   # pu
    g_max   :: Float64 = 1.0    # pu
    ξ0      :: Float64 = 0.0    # pu·s
end

# ──────────────────────────────────────────────
# Component type
# ──────────────────────────────────────────────

"""
    HydroGovernorDroopPI <: AbstractControllerComponent

PI hydro governor with permanent droop and anti-windup gate saturation.

States: `[g, ξ]`
- `g`  : gate position [pu]
- `ξ`  : integral of frequency error [pu·s]

Input:  `p.ω_pu` — per-unit rotor frequency from swing equation.

```julia
gov = HydroGovernorDroopPI(HydroGovernorParams(R=0.05, K_i=0.5))
x0  = initialize(gov, (g=0.9, ξ=0.0))
```
"""
struct HydroGovernorDroopPI <: AbstractControllerComponent
    params :: HydroGovernorParams
end

# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

states(::HydroGovernorDroopPI)   = [:g, :ξ]
n_states(::HydroGovernorDroopPI) = 2

function initialize(gov::HydroGovernorDroopPI, op)
    g0  = get(op, :g,  gov.params.g0)
    ξ0  = get(op, :ξ,  gov.params.ξ0)
    return [Float64(g0), Float64(ξ0)]
end

"""
    dynamics!(dx, x, p, _t, gov::HydroGovernorDroopPI)

State:  x = [g, ξ]
Input:  p.ω_pu  (per-unit frequency)

Anti-windup: integral is frozen when gate is saturated in the direction
of the frequency error (clamped anti-windup, IEEE 421.5 style).
"""
function dynamics!(dx, x, p, _t, gov::HydroGovernorDroopPI)
    gp    = gov.params
    g     = x[1]
    ξ     = x[2]
    ω_pu  = p.ω_pu
    Δω    = ω_pu - 1.0

    # Reference gate from droop + integral
    g_ref = clamp(gp.g0 - Δω / gp.R + gp.K_i * ξ, gp.g_min, gp.g_max)

    # Gate servo dynamics
    dx[1] = (g_ref - g) / gp.T_servo

    # Anti-windup: freeze integrator when gate saturates against error
    at_max = g >= gp.g_max - 1e-6
    at_min = g <= gp.g_min + 1e-6
    windup = (at_max && Δω < 0.0) || (at_min && Δω > 0.0)

    dx[2] = windup ? 0.0 : -Δω
    return nothing
end

"""
    outputs(x, p, _t, gov::HydroGovernorDroopPI) → NamedTuple

Returns:
- `g`     : current gate position [pu]
- `ξ`     : integral state
- `g_ref` : demanded gate reference [pu]
- `Δω`    : frequency deviation [pu]
"""
function outputs(x, p, _t, gov::HydroGovernorDroopPI)
    gp    = gov.params
    g     = x[1]
    ξ     = x[2]
    Δω    = p.ω_pu - 1.0
    g_ref = clamp(gp.g0 - Δω / gp.R + gp.K_i * ξ, gp.g_min, gp.g_max)
    return (g=g, ξ=ξ, g_ref=g_ref, Δω=Δω)
end
