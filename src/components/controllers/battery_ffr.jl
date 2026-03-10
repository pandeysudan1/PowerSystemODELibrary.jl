"""
    BatteryFFR — Battery Energy Storage System for Fast Frequency Response.

Model
-----
The BESS injects active power in proportion to frequency deviation,
filtered through a first-order measurement lag and a rate limiter.

States: `[ω_f, P_bess]`
- `ω_f`   : filtered frequency measurement [pu]
- `P_bess`: BESS output power, tracking the droop command [pu]

Equations:
    T_f   · dω_f/dt    = ω_grid - ω_f
    T_bess · dP_bess/dt = P_cmd - P_bess

    P_cmd = clamp(K_f·(1 - ω_f) + P_sched, 0, SoC_factor·P_max)

SoC (state of charge) derating:
    SoC_factor = clamp((SoC - SoC_min)/(1 - SoC_min), 0, 1)

For FFR applications, T_bess ≈ 0.05–0.2 s (power electronics response).
Typical K_f = 10–50 pu/pu (high droop gain for fast support).

Assumptions
-----------
1. BESS can discharge only (charge mode not modelled here).
2. SoC dynamics omitted (constant SoC assumed over short simulation).
3. Reactive power support not modelled.
"""

# ──────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────

"""
    BatteryFFRParams

| Field     | Unit | Description                                       |
|-----------|------|---------------------------------------------------|
| `K_f`     | pu   | Frequency droop gain (P per pu freq deviation)    |
| `T_f`     | s    | Frequency measurement filter time constant        |
| `T_bess`  | s    | BESS power converter response time                |
| `P_max`   | pu   | Maximum rated power output                        |
| `P_sched` | pu   | Scheduled (pre-disturbance) power output          |
| `SoC`     | -    | State of charge (0–1), used for derating          |
| `SoC_min` | -    | Minimum SoC below which output is derated to zero |
| `deadband`| pu   | Frequency deadband (no action within ±deadband)   |
"""
Base.@kwdef struct BatteryFFRParams
    K_f     :: Float64 = 20.0
    T_f     :: Float64 = 0.05
    T_bess  :: Float64 = 0.10
    P_max   :: Float64 = 0.20    # 20% of system base (typical BESS)
    P_sched :: Float64 = 0.0
    SoC     :: Float64 = 0.8
    SoC_min :: Float64 = 0.2
    deadband :: Float64 = 0.001  # ±0.1% (≈ ±50 mHz on 50 Hz)
end

# ──────────────────────────────────────────────
# Component type
# ──────────────────────────────────────────────

"""
    BatteryFFR <: AbstractControllerComponent

Fast-frequency-response battery storage controller.
States: `[ω_f, P_bess]`

```julia
bess = BatteryFFR(BatteryFFRParams(K_f=25.0, P_max=0.15, SoC=0.9))
x0   = initialize(bess, ())
```
"""
struct BatteryFFR <: AbstractControllerComponent
    params :: BatteryFFRParams
end

states(::BatteryFFR)   = [:ω_f, :P_bess]
n_states(::BatteryFFR) = 2

function initialize(bess::BatteryFFR, _op)
    return [1.0, bess.params.P_sched]
end

# ──────────────────────────────────────────────
# SoC derating factor
# ──────────────────────────────────────────────
function _soc_factor(p::BatteryFFRParams)
    clamp((p.SoC - p.SoC_min) / (1.0 - p.SoC_min), 0.0, 1.0)
end

# ──────────────────────────────────────────────
# Power command with deadband
# ──────────────────────────────────────────────
function _power_cmd(bp::BatteryFFRParams, ω_f::Real)
    Δω = 1.0 - ω_f
    # Deadband: no response for |Δω| < deadband
    Δω_eff = abs(Δω) > bp.deadband ? Δω : 0.0
    P_cmd  = bp.P_sched + bp.K_f * Δω_eff
    return clamp(P_cmd, 0.0, _soc_factor(bp) * bp.P_max)
end

# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

"""
    dynamics!(dx, x, p, _t, bess::BatteryFFR)

Input: `p.ω_grid` — grid frequency [pu]
"""
function dynamics!(dx, x, p, _t, bess::BatteryFFR)
    bp     = bess.params
    ω_f    = x[1];  P_bess = x[2]
    ω_grid = p.ω_grid

    dx[1] = (ω_grid - ω_f)         / bp.T_f
    dx[2] = (_power_cmd(bp, ω_f) - P_bess) / bp.T_bess
    return nothing
end

"""
    outputs(x, _p, _t, bess::BatteryFFR) → NamedTuple

Returns `(ω_f, P_bess, P_cmd, SoC_factor)`.
"""
function outputs(x, _p, _t, bess::BatteryFFR)
    bp     = bess.params
    ω_f    = x[1];  P_bess = x[2]
    P_cmd  = _power_cmd(bp, ω_f)
    return (ω_f    = ω_f,
            P_bess = P_bess,
            P_cmd  = P_cmd,
            SoC_factor = _soc_factor(bp))
end
