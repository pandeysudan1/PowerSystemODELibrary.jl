"""
    interpolation.jl — Hill-chart and efficiency-table interpolation utilities.

Provides:
  - `HillChartTable`  : bilinear interpolant over (n₁₁, Q₁₁) → η grid
  - `EfficiencyCurve` : 1-D spline η(Q₁₁) at a single operating head
  - `lookup_eta`      : dispatch over both types
  - `poly_eta`        : fast polynomial surrogate η(q, ω, g, h, pn)
"""

module Interpolation

using LinearAlgebra

export HillChartTable, EfficiencyCurve, PolyEtaSurrogate,
       lookup_eta, poly_eta, build_toy_hillchart

# ──────────────────────────────────────────────
# 1-D linear interpolation (no external dep)
# ──────────────────────────────────────────────

"""Simple 1-D linear interpolant over sorted `xs` → `ys`."""
struct Linear1D
    xs :: Vector{Float64}
    ys :: Vector{Float64}
    function Linear1D(xs, ys)
        @assert length(xs) == length(ys) >= 2
        @assert issorted(xs)
        new(Float64.(xs), Float64.(ys))
    end
end

function (itp::Linear1D)(x::Real)
    xs, ys = itp.xs, itp.ys
    x <= xs[1]   && return ys[1]
    x >= xs[end] && return ys[end]
    # Binary search for interval
    lo, hi = 1, length(xs)
    while hi - lo > 1
        mid = (lo + hi) ÷ 2
        xs[mid] <= x ? (lo = mid) : (hi = mid)
    end
    t = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + t * (ys[hi] - ys[lo])
end

# ──────────────────────────────────────────────
# 2-D bilinear interpolant
# ──────────────────────────────────────────────

"""
    HillChartTable

Bilinear interpolant of efficiency over a (n₁₁, Q₁₁) grid.

# Fields
- `n11_grid` : sorted vector of unit-speed values [rpm·m^{1/2}]
- `Q11_grid` : sorted vector of unit-discharge values [m^{1/2}]
- `eta`      : matrix of efficiency values, size (length(n11_grid), length(Q11_grid))

# Example
```julia
chart = build_toy_hillchart()
η = lookup_eta(chart, 35.0, 0.18)
```
"""
struct HillChartTable
    n11_grid :: Vector{Float64}
    Q11_grid :: Vector{Float64}
    eta      :: Matrix{Float64}
    function HillChartTable(n11, Q11, eta)
        @assert issorted(n11) && issorted(Q11)
        @assert size(eta) == (length(n11), length(Q11))
        new(Float64.(n11), Float64.(Q11), Float64.(eta))
    end
end

"""
    lookup_eta(chart::HillChartTable, n11_val, Q11_val) → η ∈ [0,1]

Bilinear interpolation on the hill chart; clamps to grid boundary.
"""
function lookup_eta(chart::HillChartTable, n11_val::Real, Q11_val::Real)
    # Clamp to grid
    n11v = clamp(n11_val, chart.n11_grid[1], chart.n11_grid[end])
    Q11v = clamp(Q11_val, chart.Q11_grid[1], chart.Q11_grid[end])

    # Find bracketing indices (n11 axis)
    i = searchsortedlast(chart.n11_grid, n11v)
    i = clamp(i, 1, length(chart.n11_grid) - 1)

    # Find bracketing indices (Q11 axis)
    j = searchsortedlast(chart.Q11_grid, Q11v)
    j = clamp(j, 1, length(chart.Q11_grid) - 1)

    # Bilinear weights
    dn = (n11v - chart.n11_grid[i]) / (chart.n11_grid[i+1] - chart.n11_grid[i])
    dq = (Q11v - chart.Q11_grid[j]) / (chart.Q11_grid[j+1] - chart.Q11_grid[j])

    η00 = chart.eta[i,   j  ]
    η10 = chart.eta[i+1, j  ]
    η01 = chart.eta[i,   j+1]
    η11 = chart.eta[i+1, j+1]

    η = (1-dn)*(1-dq)*η00 + dn*(1-dq)*η10 + (1-dn)*dq*η01 + dn*dq*η11
    return clamp(η, 0.0, 1.0)
end

# ──────────────────────────────────────────────
# 1-D efficiency curve (fixed head)
# ──────────────────────────────────────────────

"""
    EfficiencyCurve

1-D linear efficiency interpolant η(Q₁₁) measured at a single reference head.
Useful as a reduced model when head variation is small.
"""
struct EfficiencyCurve
    itp :: Linear1D
end

EfficiencyCurve(Q11_vals, eta_vals) = EfficiencyCurve(Linear1D(Q11_vals, eta_vals))

"""
    lookup_eta(curve::EfficiencyCurve, _n11, Q11_val) → η

Look up efficiency from a 1-D curve; `n11` argument is ignored.
"""
lookup_eta(curve::EfficiencyCurve, _n11::Real, Q11_val::Real) = curve.itp(Q11_val)

# ──────────────────────────────────────────────
# Polynomial surrogate
# ──────────────────────────────────────────────

"""
    PolyEtaSurrogate

Low-order polynomial surrogate for turbine efficiency, calibrated to match
best-efficiency point (BEP) and realistic off-design behaviour.

η(q, ω, g, h, pn) ≈ η_bep - c2·(q - q_bep)² - c3·(ω - 1)²

# Fields
- `η_bep` : peak efficiency at best-efficiency point
- `q_bep` : normalised flow at BEP (≈ gate opening at BEP ≈ 0.9)
- `c2`    : second-order coefficient for flow deviation
- `c3`    : second-order coefficient for speed deviation
"""
struct PolyEtaSurrogate
    η_bep :: Float64
    q_bep :: Float64
    c2    :: Float64
    c3    :: Float64
end

"""Default polynomial surrogate with BEP η=0.92, q_bep=0.9."""
PolyEtaSurrogate() = PolyEtaSurrogate(0.92, 0.9, 0.18, 0.25)

"""
    poly_eta(s::PolyEtaSurrogate, q_n, ω_pu, g, h_n, p_n) → η

Evaluate the polynomial efficiency surrogate.
- `q_n`  : normalised turbine flow (pu)
- `ω_pu` : per-unit rotor speed
- `g`    : gate opening (pu)  — used only for flow rescaling
- `h_n`  : normalised net head (pu)
- `p_n`  : rated power (unused in this surrogate, included for interface parity)
"""
function poly_eta(s::PolyEtaSurrogate, q_n::Real, ω_pu::Real,
                  _g::Real, _h_n::Real, _p_n::Real)
    η = s.η_bep - s.c2 * (q_n - s.q_bep)^2 - s.c3 * (ω_pu - 1.0)^2
    return clamp(η, 0.1, 1.0)
end

"""
    lookup_eta(s::PolyEtaSurrogate, q_n, ω_pu, g, h_n, p_n) → η

Unified dispatch interface for efficiency evaluation.
"""
lookup_eta(s::PolyEtaSurrogate, q_n::Real, ω_pu::Real,
           g::Real, h_n::Real, p_n::Real) = poly_eta(s, q_n, ω_pu, g, h_n, p_n)

# ──────────────────────────────────────────────
# Toy hill-chart for examples / tests (no external data)
# ──────────────────────────────────────────────

"""
    build_toy_hillchart(; n_pts=7) → HillChartTable

Construct a synthetic 7×7 Francis-turbine hill chart centred at
n₁₁ = 35 rpm·m^{1/2} and Q₁₁ = 0.18 m^{1/2} with peak η = 0.93.
Suitable for demonstrations when no real data is available.
"""
function build_toy_hillchart(; n_pts::Int=7)
    n11_grid = range(28.0, 42.0; length=n_pts) |> collect
    Q11_grid = range(0.12, 0.24; length=n_pts) |> collect

    n11_bep, Q11_bep = 35.0, 0.18
    η_peak           = 0.93

    eta = [η_peak * exp(-0.5 * ((n - n11_bep)^2 / 14.0 + (q - Q11_bep)^2 / 0.003))
           for n in n11_grid, q in Q11_grid]

    return HillChartTable(n11_grid, Q11_grid, eta)
end

end # module Interpolation
