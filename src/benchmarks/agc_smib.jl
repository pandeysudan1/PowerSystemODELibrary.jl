"""
    agc_smib.jl — AGC-SMIB hydro benchmark (full 4-state model).

States: [ω_pu, q_n, g, ξ]
------------------------------------------------------------------------
  ω_pu : per-unit rotor frequency         (swing equation output)
  q_n  : normalised turbine flow [pu]     (penstock / turbine state)
  g    : gate opening [pu]                (governor servo state)
  ξ    : integral of frequency error      (governor I-term state)

Equations (AGC-SMIB benchmark form)
------------------------------------------------------------------------
  M · dω/dt   = p_m - p_L - D·(ω_pu - 1)
  dq_n/dt     = (g - q_n) / T_w
  dg/dt       = (g_ref - g) / T_servo
  dξ/dt       = -(ω_pu - 1)   [anti-windup applied]

  g_ref = clamp(g0 - (ω_pu - 1)/R + K_i·ξ,  g_min, g_max)
  h_n   = max(ε_h, 1 - K_head·q_n²)
  p_m   = q_n · h_n · η(q_n, ω_pu, g, h_n, p_n)

The efficiency η is swappable via a function / surrogate / hill-chart.

Anti-windup: ξ̇ = 0 when gate is saturated against the direction of Δω.

Reference parameters from: Pérez-Díaz et al. (2014) / Kundur §15.4.
"""

# ──────────────────────────────────────────────
# AGC-SMIB parameter struct
# ──────────────────────────────────────────────

"""
    AGCSMIBParams

Full parameter set for the 4-state AGC-SMIB hydro benchmark.

| Field     | Unit  | Description                                     |
|-----------|-------|-------------------------------------------------|
| `M`       | s     | Machine inertia (= 2H)                          |
| `D`       | pu    | Damping coefficient                             |
| `T_w`     | s     | Water-starting time                             |
| `T_servo` | s     | Servomotor time constant                        |
| `R`       | pu/pu | Permanent droop                                 |
| `K_i`     | 1/s   | Integral gain                                   |
| `K_head`  | pu    | Head-loss coefficient                           |
| `g0`      | pu    | Nominal gate (operating point)                  |
| `g_min`   | pu    | Gate minimum                                    |
| `g_max`   | pu    | Gate maximum                                    |
| `p_n`     | pu    | Rated power (= 1.0)                             |
| `ε_h`     | pu    | Head floor (singularity guard)                  |
| `eta_fn`  | -     | Efficiency function  η(q,ω,g,h,pn)              |
"""
Base.@kwdef struct AGCSMIBParams
    M       :: Float64   = 12.0
    D       :: Float64   = 2.0
    T_w     :: Float64   = 1.0
    T_servo :: Float64   = 0.2
    R       :: Float64   = 0.05
    K_i     :: Float64   = 0.5
    K_head  :: Float64   = 0.0
    g0      :: Float64   = 0.9
    g_min   :: Float64   = 0.05
    g_max   :: Float64   = 1.0
    p_n     :: Float64   = 1.0
    ε_h     :: Float64   = 0.05
    eta_fn  :: Any       = PolyEtaSurrogate()
end

# ──────────────────────────────────────────────
# Component type
# ──────────────────────────────────────────────

"""
    AGCSMIBBenchmark <: AbstractHydroComponent

Self-contained 4-state hydro AGC-SMIB benchmark model.
States: `[ω_pu, q_n, g, ξ]`

The efficiency model is swappable at construction time:
```julia
# Default polynomial surrogate
bench = AGCSMIBBenchmark()

# Hill-chart lookup
chart = build_toy_hillchart()
bench = AGCSMIBBenchmark(AGCSMIBParams(eta_fn=chart))

# Custom callable
bench = AGCSMIBBenchmark(AGCSMIBParams(eta_fn=(q,ω,g,h,pn)->0.91))
```
"""
struct AGCSMIBBenchmark <: AbstractHydroComponent
    params :: AGCSMIBParams
end

AGCSMIBBenchmark() = AGCSMIBBenchmark(AGCSMIBParams())

states(::AGCSMIBBenchmark)   = [:ω_pu, :q_n, :g, :ξ]
n_states(::AGCSMIBBenchmark) = 4

"""
    initialize(bench, op) → [ω0, q0, g0, ξ0]

`op` may specify any subset of `:ω`, `:q_n`, `:g`, `:ξ`.
Defaults: ω=1, q_n=g0, g=g0, ξ=0.
"""
function initialize(bench::AGCSMIBBenchmark, op)
    bp = bench.params
    ω0 = get(op, :ω,   1.0)
    q0 = get(op, :q_n, bp.g0)   # at steady state q_n ≈ g
    g0 = get(op, :g,   bp.g0)
    ξ0 = get(op, :ξ,   0.0)
    return [Float64(ω0), Float64(q0), Float64(g0), Float64(ξ0)]
end

# ──────────────────────────────────────────────
# Core ODE
# ──────────────────────────────────────────────

"""
    dynamics!(dx, x, p, _t, bench::AGCSMIBBenchmark)

State: x = [ω_pu, q_n, g, ξ]
Input (from `p`):
- `p.p_L`  : load demand [pu]   (step here for disturbance)
- `p.ΔP_agc` : AGC correction term [pu]  (optional, default 0)

The gate reference and anti-windup are computed internally.
"""
function dynamics!(dx, x, p, _t, bench::AGCSMIBBenchmark)
    bp  = bench.params
    ω   = x[1];  q_n = x[2];  g = x[3];  ξ = x[4]
    Δω  = ω - 1.0

    # Load and optional AGC
    p_L     = p.p_L
    ΔP_agc  = hasfield(typeof(p), :ΔP_agc) ? p.ΔP_agc : 0.0

    # Governor reference (droop + integral + AGC)
    g_ref = clamp(bp.g0 - Δω / bp.R + bp.K_i * ξ + ΔP_agc,
                  bp.g_min, bp.g_max)

    # Head characteristic
    h_n = max(bp.ε_h, 1.0 - bp.K_head * q_n^2)

    # Efficiency
    η = _agc_eta(bp.eta_fn, q_n, ω, g, h_n, bp.p_n)

    # Mechanical power
    p_m = q_n * h_n * η

    # Swing equation
    dx[1] = (p_m - p_L - bp.D * Δω) / bp.M

    # Penstock / turbine flow dynamics
    dx[2] = (g - q_n) / bp.T_w

    # Gate servo
    dx[3] = (g_ref - g) / bp.T_servo

    # Integral + anti-windup
    at_max = g >= bp.g_max - 1e-6
    at_min = g <= bp.g_min + 1e-6
    windup = (at_max && Δω < 0.0) || (at_min && Δω > 0.0)
    dx[4]  = windup ? 0.0 : -Δω

    return nothing
end

"""
    outputs(x, p, _t, bench::AGCSMIBBenchmark) → NamedTuple

Returns all observable quantities at the current state.
"""
function outputs(x, p, _t, bench::AGCSMIBBenchmark)
    bp  = bench.params
    ω   = x[1];  q_n = x[2];  g = x[3];  ξ = x[4]
    Δω  = ω - 1.0

    g_ref = clamp(bp.g0 - Δω / bp.R + bp.K_i * ξ, bp.g_min, bp.g_max)
    h_n   = max(bp.ε_h, 1.0 - bp.K_head * q_n^2)
    η     = _agc_eta(bp.eta_fn, q_n, ω, g, h_n, bp.p_n)
    p_m   = q_n * h_n * η

    return (ω_pu=ω, q_n=q_n, g=g, ξ=ξ,
            h_n=h_n, p_m=p_m, η=η, g_ref=g_ref,
            p_L=p.p_L, Δω=Δω)
end

# ──────────────────────────────────────────────
# η dispatch
# ──────────────────────────────────────────────

_agc_eta(s::PolyEtaSurrogate, q, ω, g, h, pn) = poly_eta(s, q, ω, g, h, pn)
_agc_eta(c::HillChartTable,   q, _ω, _g, h, _pn) =
    lookup_eta(c, 35.0, q / max(h, 0.01)^0.5)
_agc_eta(c::EfficiencyCurve,  q, _ω, _g, h, _pn) =
    lookup_eta(c, 0.0, q / max(h, 0.01)^0.5)
_agc_eta(f, q, ω, g, h, pn) = f(q, ω, g, h, pn)   # generic callable / NN

# ──────────────────────────────────────────────
# Steady-state equilibrium finder
# ──────────────────────────────────────────────

"""
    agc_smib_equilibrium(bp::AGCSMIBParams, p_L0) → NamedTuple

Compute the steady-state operating point for load `p_L0` [pu].

At steady state:
  ω = 1, q_n = g = g0 (from droop + integral action restoring to ω=1),
  h_n = 1 - K_head·g0², p_m = g0·h_n·η_ss = p_L0
"""
function agc_smib_equilibrium(bp::AGCSMIBParams, p_L0::Real)
    # At SS: ω=1, ξ=0, g=g0 → solve for g0 such that p_m = p_L0
    # p_m = g·h_n·η = p_L0
    # Simple iteration
    g_ss = p_L0  # initial guess
    for _ in 1:50
        h_ss  = max(bp.ε_h, 1.0 - bp.K_head * g_ss^2)
        η_ss  = _agc_eta(bp.eta_fn, g_ss, 1.0, g_ss, h_ss, bp.p_n)
        p_m   = g_ss * h_ss * η_ss
        err   = p_m - p_L0
        # Newton step: dp_m/dg ≈ h·η (ignoring coupling)
        dpdg  = h_ss * η_ss
        g_ss -= err / max(dpdg, 0.01)
        g_ss  = clamp(g_ss, bp.g_min, bp.g_max)
        abs(err) < 1e-8 && break
    end
    h_ss = max(bp.ε_h, 1.0 - bp.K_head * g_ss^2)
    η_ss = _agc_eta(bp.eta_fn, g_ss, 1.0, g_ss, h_ss, bp.p_n)
    # Integral state needed so g_ref = g_ss when ω=1, ξ=ξ_ss:
    #   g0 + K_i*ξ_ss = g_ss  →  ξ_ss = (g_ss - g0)/K_i
    ξ_ss = bp.K_i > 0.0 ? (g_ss - bp.g0) / bp.K_i : 0.0
    return (ω=1.0, q_n=g_ss, g=g_ss, ξ=ξ_ss,
            h_n=h_ss, p_m=g_ss*h_ss*η_ss, η=η_ss)
end
