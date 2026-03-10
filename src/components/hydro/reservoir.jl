"""
    ReservoirMassBalance — lumped reservoir storage model.

Model
-----
    A_r · dh_r/dt = Q_in(t) - Q_out

States:  h_r  [m]  water level above datum
Input:   Q_out [m³/s] from penstock (passed via `p.Q_out`)
Output:  H_net = h_r - h_tail [m]

Assumptions
-----------
1. Uniform (well-mixed) water level — no spatial gradients.
2. Natural inflow Q_in is a deterministic function of time or constant.
3. Intake head losses are negligible (can be added via h_tail offset).
"""

# ──────────────────────────────────────────────
# Parameter struct
# ──────────────────────────────────────────────

"""
    ReservoirParams

Parameters for the reservoir mass-balance model.

| Field    | Unit  | Description                                    |
|----------|-------|------------------------------------------------|
| `A_r`    | m²    | Reservoir surface area                         |
| `h_r0`   | m     | Initial water level                            |
| `h_tail` | m     | Tailwater elevation (reference for net head)   |
| `Q_in`   | m³/s  | Natural inflow function `Q_in(t)`              |
| `h_min`  | m     | Minimum operating level (soft constraint)      |
| `h_max`  | m     | Maximum flood level (soft constraint)          |
"""
Base.@kwdef struct ReservoirParams
    A_r    :: Float64  = 1.0e6          # 1 km² surface area
    h_r0   :: Float64  = 250.0
    h_tail :: Float64  = 0.0
    Q_in   :: Function = _ -> 25.0      # constant 25 m³/s
    h_min  :: Float64  = 240.0
    h_max  :: Float64  = 260.0
end

# ──────────────────────────────────────────────
# Component type
# ──────────────────────────────────────────────

"""
    ReservoirMassBalance <: AbstractHydroComponent

Lumped reservoir storage with a single state: water level `h_r` [m].

```julia
res = ReservoirMassBalance(ReservoirParams(A_r=5e5, h_r0=280.0))
x0  = initialize(res, (Q_out=20.0,))
```
"""
struct ReservoirMassBalance <: AbstractHydroComponent
    params :: ReservoirParams
end

# ──────────────────────────────────────────────
# Component interface
# ──────────────────────────────────────────────

states(::ReservoirMassBalance)   = [:h_r]
n_states(::ReservoirMassBalance) = 1

"""
    initialize(res::ReservoirMassBalance, op) → [h_r0]

`op` may contain `:h_r` to override the default initial level.
"""
function initialize(res::ReservoirMassBalance, op)
    h_r0 = get(op, :h_r, res.params.h_r0)
    return [Float64(h_r0)]
end

"""
    dynamics!(dx, x, p, t, res::ReservoirMassBalance)

`p` must expose `p.Q_out` [m³/s] (turbine discharge from penstock model).
"""
function dynamics!(dx, x, p, t, res::ReservoirMassBalance)
    rp    = res.params
    Q_in  = rp.Q_in(t)
    Q_out = p.Q_out
    dx[1] = (Q_in - Q_out) / rp.A_r
    return nothing
end

"""
    outputs(x, _p, _t, res::ReservoirMassBalance) → NamedTuple

Returns `(h_r, H_net)` where `H_net = h_r - h_tail` [m].
"""
function outputs(x, _p, _t, res::ReservoirMassBalance)
    h_r   = x[1]
    H_net = h_r - res.params.h_tail
    return (h_r=h_r, H_net=H_net)
end
