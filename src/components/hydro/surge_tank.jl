"""
    SurgeTank — simple surge tank (differential or throttled).

Model
-----
Two-state model for a cylindrical surge tank connected between the
upstream tunnel and the penstock:

    A_s · dz_s/dt = Q_t - Q_p                  (level balance)
    T_t · dQ_t/dt = H_res - z_s - R_t·Q_t²·sign(Q_t)  (tunnel momentum)

Per-unit (normalised by rated head H_r and rated flow Q_r):

    (A_s·H_r/Q_r) · dz/dt = q_t - q_p
    T_t           · dq_t/dt = h_res - z - r_t·q_t·|q_t|

States:  z  (surge-tank level above datum, pu)
         q_t (tunnel flow, pu)
Inputs:  h_res (reservoir head, pu), q_p (penstock flow, pu)

Assumptions
-----------
1. Cylindrical tank with constant cross-section A_s.
2. Throttle loss at tank entrance represented by r_t (pu).
3. Tank is open to atmosphere — no air cushion.
4. No wave reflections inside tank (lumped model).
"""

# ──────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────

"""
    SurgeTankParams

| Field  | Unit | Description                                           |
|--------|------|-------------------------------------------------------|
| `T_s`  | s    | Level time constant  A_s·H_r/Q_r  (≈ 20–60 s)        |
| `T_t`  | s    | Tunnel water-starting time                            |
| `r_t`  | pu   | Tunnel + throttle friction loss coefficient           |
| `z0`   | pu   | Initial surge-tank level                             |
| `q_t0` | pu   | Initial tunnel flow                                   |
"""
Base.@kwdef struct SurgeTankParams
    T_s  :: Float64 = 40.0   # [s]
    T_t  :: Float64 = 3.0    # [s]  tunnel is longer than penstock
    r_t  :: Float64 = 0.05   # pu
    z0   :: Float64 = 1.0    # pu  (= rated head reference)
    q_t0 :: Float64 = 0.9    # pu
end

# ──────────────────────────────────────────────
# Component type
# ──────────────────────────────────────────────

"""
    SurgeTank <: AbstractHydroComponent

Simple differential surge tank — two states: `[z_s, q_t]`.

```julia
st = SurgeTank(SurgeTankParams(T_s=50.0, T_t=4.0))
x0 = initialize(st, (z=1.0, q_t=0.9))
```
"""
struct SurgeTank <: AbstractHydroComponent
    params :: SurgeTankParams
end

# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

states(::SurgeTank)   = [:z_s, :q_t]
n_states(::SurgeTank) = 2

function initialize(st::SurgeTank, op)
    z0   = get(op, :z,   st.params.z0)
    q_t0 = get(op, :q_t, st.params.q_t0)
    return [Float64(z0), Float64(q_t0)]
end

"""
    dynamics!(dx, x, p, _t, st::SurgeTank)

Inputs via `p`:
- `p.h_res` : reservoir head [pu]
- `p.q_p`   : penstock flow [pu]
"""
function dynamics!(dx, x, p, _t, st::SurgeTank)
    sp  = st.params
    z   = x[1]
    q_t = x[2]
    q_p = p.q_p

    dx[1] = (q_t - q_p) / sp.T_s
    dx[2] = (p.h_res - z - sp.r_t * q_t * abs(q_t)) / sp.T_t
    return nothing
end

"""
    outputs(x, _p, _t, st::SurgeTank) → (z_s, q_t, h_at_penstock)

`h_at_penstock` is the head delivered to the penstock inlet (= z_s, pu).
"""
function outputs(x, _p, _t, st::SurgeTank)
    z_s = x[1]
    q_t = x[2]
    return (z_s=z_s, q_t=q_t, h_at_penstock=z_s)
end
