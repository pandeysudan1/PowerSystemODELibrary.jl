"""
    RigidPenstock — inelastic (rigid water-column) penstock model.

Model
-----
Momentum equation for an incompressible, rigid water column:

    (L/gA) · dQ/dt = H_res - H_turb - R·Q²·sign(Q)

In per-unit form (normalised by rated flow Q_r and rated head H_r):

    T_w · dq/dt = h_res - h_turb - r_f·q²·sign(q)

where:
  T_w  = L·Q_r / (g·A·H_r)   water-starting time [s]
  q    = Q/Q_r                normalised flow (pu)   — STATE
  h_res= H_res/H_r            normalised reservoir head (pu) — input
  h_turb= H_turb/H_r          normalised turbine head (pu)  — output
  r_f  = friction loss coefficient (dimensionless)

Assumptions
-----------
1. Rigid water column (no water-hammer wave propagation).
2. Constant cross-sectional area A along penstock length L.
3. Friction losses ~ R·Q² (Darcy-Weisbach fully turbulent).
4. Valid for T_w ≤ ~2 s; for longer penstocks use elastic model.
"""

# ──────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────

"""
    PenstockParams

| Field  | Unit | Description                                        |
|--------|------|----------------------------------------------------|
| `T_w`  | s    | Water-starting time L·Q_r/(g·A·H_r)               |
| `r_f`  | pu   | Friction loss coefficient (0 = frictionless)       |
| `q_r`  | pu   | Rated flow (= 1.0 in pu by definition)             |
| `q0`   | pu   | Initial flow (operating point)                     |
"""
Base.@kwdef struct PenstockParams
    T_w :: Float64 = 1.0    # [s]   typical range 0.5–2.5 s
    r_f :: Float64 = 0.02   # pu    ~2% friction loss at rated flow
    q_r :: Float64 = 1.0    # pu    rated flow (usually 1.0)
    q0  :: Float64 = 0.9    # pu    initial normalised flow
end

# ──────────────────────────────────────────────
# Component type
# ──────────────────────────────────────────────

"""
    RigidPenstock <: AbstractHydroComponent

Rigid water-column penstock with one state: normalised flow `q` [pu].

The net head delivered to the turbine is computed from the momentum equation:

    h_turb = h_res - T_w·dq/dt - r_f·q²   (quasi-steady rearrangement)

In the ODE form, `dq/dt` is the state derivative; `h_turb` is an output.

```julia
pen = RigidPenstock(PenstockParams(T_w=1.2, r_f=0.03))
x0  = initialize(pen, (q=0.9,))
```
"""
struct RigidPenstock <: AbstractHydroComponent
    params :: PenstockParams
end

# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

states(::RigidPenstock)   = [:q_pen]
n_states(::RigidPenstock) = 1

"""
    initialize(pen, op) → [q0]

`op` may contain `:q` to override the default initial flow.
"""
function initialize(pen::RigidPenstock, op)
    q0 = get(op, :q, pen.params.q0)
    return [Float64(q0)]
end

"""
    dynamics!(dx, x, p, t, pen::RigidPenstock)

State:  x[1] = q [pu]
Inputs (from `p`):
  - `p.h_res`  : reservoir head [pu]
  - `p.h_turb` : turbine inlet head [pu]  (from turbine model)

The ODE is:
    dq/dt = (h_res - h_turb - r_f·q·|q|) / T_w
"""
function dynamics!(dx, x, p, _t, pen::RigidPenstock)
    pp    = pen.params
    q     = x[1]
    h_res = p.h_res
    h_t   = p.h_turb
    dx[1] = (h_res - h_t - pp.r_f * q * abs(q)) / pp.T_w
    return nothing
end

"""
    outputs(x, p, _t, pen::RigidPenstock) → NamedTuple

Returns:
- `q`      : penstock flow [pu]
- `h_pen`  : head available at turbine inlet (= h_res - friction) [pu]
"""
function outputs(x, p, _t, pen::RigidPenstock)
    q    = x[1]
    h_pen = p.h_res - pen.params.r_f * q * abs(q)
    return (q=q, h_pen=h_pen)
end

# ──────────────────────────────────────────────
# Convenience: compute T_w from physical parameters
# ──────────────────────────────────────────────

"""
    water_starting_time(L, A_cross, Q_r, H_r; g=9.81) → T_w [s]

Compute the water-starting time from physical penstock geometry:
    T_w = L·Q_r / (g·A·H_r)

# Arguments
- `L`       : penstock length [m]
- `A_cross` : cross-sectional area [m²]
- `Q_r`     : rated flow [m³/s]
- `H_r`     : rated net head [m]
"""
water_starting_time(L, A_cross, Q_r, H_r; g=9.81) = L * Q_r / (g * A_cross * H_r)
