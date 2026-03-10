"""
    FrancisHillChart — Francis turbine model with hill-chart efficiency lookup.

Model
-----
Algebraic power output (quasi-steady; no turbine inertia):

    p_m = q · h_n · η(n₁₁, Q₁₁)

where the reduced variables are:
    n₁₁ = ω_pu · ω_r_rpm · D / √(h_n · H_r)   [rpm·m^{1/2}]
    Q₁₁ = q · Q_r / (D² · √(h_n · H_r))        [m^{1/2}]

and η is looked up from a `HillChartTable` or a surrogate.

This component is stateless — it is a pure algebraic map:
    (q, h_n, ω_pu) → (p_m, η)

It is used inside `ReducedOrderFrancisTurbine` and the AGC benchmark.

Units / conventions
-------------------
- q    : normalised flow (pu, = Q/Q_r)
- h_n  : normalised net head (pu, = H_net/H_r)
- ω_pu : per-unit speed (= 1.0 at synchronous speed)
- p_m  : normalised mechanical power output (pu)
"""

# ──────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────

"""
    FrancisHillChartParams

| Field      | Unit        | Description                                    |
|------------|-------------|------------------------------------------------|
| `D`        | m           | Runner diameter                                |
| `Q_r`      | m³/s        | Rated volumetric flow                          |
| `H_r`      | m           | Rated net head                                 |
| `ω_r_rpm`  | rpm         | Synchronous speed                              |
| `η_mech`   | -           | Mechanical / bearing loss factor (≤1)          |
| `chart`    | any         | Hill-chart object (HillChartTable, EfficiencyCurve, PolyEtaSurrogate) |
"""
Base.@kwdef struct FrancisHillChartParams
    D       :: Float64 = 1.8         # [m]
    Q_r     :: Float64 = 25.0        # [m³/s]
    H_r     :: Float64 = 300.0       # [m]
    ω_r_rpm :: Float64 = 300.0       # [rpm]
    η_mech  :: Float64 = 0.98        # bearing / seal losses
    chart   :: Any     = PolyEtaSurrogate()
end

# ──────────────────────────────────────────────
# Component type (stateless algebraic)
# ──────────────────────────────────────────────

"""
    FrancisHillChart <: AbstractHydroComponent

Algebraic (zero-state) Francis turbine efficiency map.
Computes mechanical power from flow, head, and speed via hill-chart lookup.

```julia
p   = FrancisHillChartParams(D=1.8, Q_r=25.0, H_r=300.0, chart=build_toy_hillchart())
fhc = FrancisHillChart(p)
out = turbine_power(fhc, 0.9, 1.0, 0.0, 0.95)
```
"""
struct FrancisHillChart <: AbstractHydroComponent
    params :: FrancisHillChartParams
end

states(::FrancisHillChart)   = Symbol[]
n_states(::FrancisHillChart) = 0
initialize(::FrancisHillChart, _op) = Float64[]

# dynamics! is a no-op for algebraic components
dynamics!(_dx, _x, _p, _t, ::FrancisHillChart) = nothing

# ──────────────────────────────────────────────
# Core algebraic map
# ──────────────────────────────────────────────

"""
    turbine_power(fhc::FrancisHillChart, q, ω_pu, g, h_n) → (p_m, η, n11, Q11)

Compute mechanical power output from the Francis hill chart.

# Arguments
- `q`    : normalised flow [pu]
- `ω_pu` : per-unit speed
- `g`    : gate opening [pu]  (passed to surrogate if used)
- `h_n`  : normalised net head [pu]

# Returns NamedTuple
- `p_m`  : mechanical power [pu]
- `η`    : turbine efficiency (0–1)
- `n11`  : unit speed [rpm·m^{1/2}]
- `Q11`  : unit discharge [m^{1/2}]
"""
function turbine_power(fhc::FrancisHillChart, q::Real, ω_pu::Real,
                       g::Real, h_n::Real)
    fp = fhc.params
    h_n_safe = max(h_n, 0.01)          # guard against zero head
    H_abs    = h_n_safe * fp.H_r       # [m]  absolute head

    # Reduced variables
    n_rpm = ω_pu * fp.ω_r_rpm
    n11v  = n_rpm * fp.D / sqrt(H_abs)
    Q11v  = (q * fp.Q_r) / (fp.D^2 * sqrt(H_abs))

    # Efficiency lookup — dispatch on chart type
    η = _eval_efficiency(fp.chart, q, ω_pu, g, h_n_safe, n11v, Q11v)
    η_total = η * fp.η_mech

    p_m = q * h_n_safe * η_total
    return (p_m=p_m, η=η_total, n11=n11v, Q11=Q11v)
end

# ──────────────────────────────────────────────
# Dispatch on chart type
# ──────────────────────────────────────────────

# HillChartTable: bilinear lookup on (n₁₁, Q₁₁)
_eval_efficiency(chart::HillChartTable, _q, _ω, _g, _h,
                 n11v, Q11v) = lookup_eta(chart, n11v, Q11v)

# EfficiencyCurve: 1-D lookup on Q₁₁
_eval_efficiency(curve::EfficiencyCurve, _q, _ω, _g, _h,
                 _n11, Q11v) = lookup_eta(curve, 0.0, Q11v)

# PolyEtaSurrogate: polynomial in (q, ω, g, h)
_eval_efficiency(s::PolyEtaSurrogate, q, ω, g, h,
                 _n11, _Q11) = poly_eta(s, q, ω, g, h, 1.0)

# Callable / generic surrogate: call(q, ω, g, h)
_eval_efficiency(f, q, ω, g, h, _n11, _Q11) = f(q, ω, g, h)

"""
    outputs(x, p, _t, fhc::FrancisHillChart) → NamedTuple

Convenience wrapper; reads `q`, `ω_pu`, `g`, `h_n` from `p`.
"""
function outputs(_x, p, _t, fhc::FrancisHillChart)
    return turbine_power(fhc, p.q, p.ω_pu, p.g, p.h_n)
end
