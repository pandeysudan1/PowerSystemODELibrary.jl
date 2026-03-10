"""
    ReducedOrderFrancisTurbine — 1-state reduced-order Francis turbine model.

Model
-----
Standard IEEE/IEC reduced-order hydro turbine (Kundur §15.3):

    T_w · dq_n/dt = g - q_n          (penstock + runner dynamics, linearised)
    h_n = max(ε_h, 1 - K_head·q_n²)  (head characteristic)
    p_m = q_n · h_n · η(q_n, ω_pu, g, h_n, p_n)   (power)

where:
  q_n  : normalised turbine flow (pu)  — STATE
  g    : gate opening (pu)             — INPUT from governor
  h_n  : normalised net head (pu)      — algebraic
  p_m  : mechanical power (pu)         — output

The `η` function is swappable via the `eta_model` field:
  - `PolyEtaSurrogate()`    : fast polynomial (default)
  - `HillChartTable`        : bilinear hill-chart
  - `EfficiencyCurve`       : 1-D curve
  - Any callable f(q,ω,g,h) : custom surrogate or Neural ODE wrapper

Assumption: head losses in the penstock are absorbed into K_head;
            water-starting time T_w = L·Q_r/(g·A·H_r) [s].
"""

# ──────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────

"""
    ReducedOrderTurbineParams

| Field      | Unit | Description                                       |
|------------|------|---------------------------------------------------|
| `T_w`      | s    | Water-starting time (≈ 1–2 s typical)             |
| `K_head`   | pu   | Head-loss coefficient (≈ 0.28 for Francis)        |
| `p_n`      | pu   | Rated power reference (= 1.0 by definition)       |
| `q0`       | pu   | Initial flow at operating point                   |
| `ε_h`      | pu   | Minimum head floor (avoids singularity)           |
| `eta_model`| -    | Efficiency model (PolyEtaSurrogate default)       |
"""
Base.@kwdef struct ReducedOrderTurbineParams
    T_w       :: Float64 = 1.0
    K_head    :: Float64 = 0.28
    p_n       :: Float64 = 1.0
    q0        :: Float64 = 0.9
    ε_h       :: Float64 = 0.05
    eta_model :: Any     = PolyEtaSurrogate()
end

# ──────────────────────────────────────────────
# Component type
# ──────────────────────────────────────────────

"""
    ReducedOrderFrancisTurbine <: AbstractHydroComponent

One-state reduced-order Francis turbine.  State: `q_n` (normalised flow, pu).

The efficiency model is swappable at construction time:
```julia
# Polynomial surrogate (default)
t1 = ReducedOrderFrancisTurbine(ReducedOrderTurbineParams())

# Hill-chart lookup
chart = build_toy_hillchart()
t2 = ReducedOrderFrancisTurbine(ReducedOrderTurbineParams(eta_model=chart))

# Custom callable
t3 = ReducedOrderFrancisTurbine(
         ReducedOrderTurbineParams(eta_model=(q,ω,g,h)->0.9))
```
"""
struct ReducedOrderFrancisTurbine <: AbstractHydroComponent
    params :: ReducedOrderTurbineParams
end

# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

states(::ReducedOrderFrancisTurbine)   = [:q_n]
n_states(::ReducedOrderFrancisTurbine) = 1

function initialize(t::ReducedOrderFrancisTurbine, op)
    q0 = get(op, :q_n, t.params.q0)
    return [Float64(q0)]
end

"""
    dynamics!(dx, x, p, _t, turb::ReducedOrderFrancisTurbine)

State:  x[1] = q_n [pu]
Input:  `p.g` = gate opening [pu]

Equation:  dq_n/dt = (g - q_n) / T_w
"""
function dynamics!(dx, x, p, _t, turb::ReducedOrderFrancisTurbine)
    tp  = turb.params
    q_n = x[1]
    g   = p.g
    dx[1] = (g - q_n) / tp.T_w
    return nothing
end

"""
    outputs(x, p, _t, turb::ReducedOrderFrancisTurbine) → NamedTuple

Returns:
- `q_n` : turbine flow [pu]
- `h_n` : normalised net head [pu]
- `p_m` : mechanical power [pu]
- `η`   : turbine efficiency
"""
function outputs(x, p, _t, turb::ReducedOrderFrancisTurbine)
    tp  = turb.params
    q_n = x[1]
    ω   = get(p, :ω_pu, 1.0)
    g   = get(p, :g,    q_n)     # default g ≈ q_n at steady state

    h_n = max(tp.ε_h, 1.0 - tp.K_head * q_n^2)
    η   = _turbine_eta(tp.eta_model, q_n, ω, g, h_n, tp.p_n)
    p_m = q_n * h_n * η
    return (q_n=q_n, h_n=h_n, p_m=p_m, η=η)
end

# ──────────────────────────────────────────────
# η dispatch (same as FrancisHillChart internals)
# ──────────────────────────────────────────────

_turbine_eta(s::PolyEtaSurrogate, q, ω, g, h, pn) = poly_eta(s, q, ω, g, h, pn)
_turbine_eta(c::HillChartTable, q, _ω, _g, h, _pn) = begin
    # approximate reduced variables from q, h
    Q11v = q / max(h, 0.01)^0.5
    lookup_eta(c, 35.0, Q11v)   # use nominal n11 when speed not tracked
end
_turbine_eta(c::EfficiencyCurve, q, _ω, _g, h, _pn) =
    lookup_eta(c, 0.0, q / max(h, 0.01)^0.5)
_turbine_eta(f, q, ω, g, h, _pn) = f(q, ω, g, h)  # generic callable

# ──────────────────────────────────────────────
# Standalone power calculation (no state needed)
# ──────────────────────────────────────────────

"""
    turbine_power_pu(params::ReducedOrderTurbineParams, q_n, ω_pu, g) → (p_m, h_n, η)

Algebraic power output for given flow `q_n`, speed `ω_pu`, gate `g`.
Useful for steady-state initialisation and parameter sweeps.
"""
function turbine_power_pu(params::ReducedOrderTurbineParams,
                          q_n::Real, ω_pu::Real, g::Real)
    h_n = max(params.ε_h, 1.0 - params.K_head * q_n^2)
    η   = _turbine_eta(params.eta_model, q_n, ω_pu, g, h_n, params.p_n)
    p_m = q_n * h_n * η
    return (p_m=p_m, h_n=h_n, η=η)
end
