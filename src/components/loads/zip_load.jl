"""
    ZIPLoad — constant-Impedance / constant-Current / constant-Power load model.

Model
-----
Active and reactive power as a function of per-unit voltage:

    P = P0 · [a_Z·(V/V0)² + a_I·(V/V0) + a_P]
    Q = Q0 · [b_Z·(V/V0)² + b_I·(V/V0) + b_P]

Coefficients must satisfy:  a_Z + a_I + a_P = 1
                             b_Z + b_I + b_P = 1

This is a purely algebraic component (no differential states).

Frequency dependence (optional):
    P → P · (1 + K_pf·(f - f₀))
    Q → Q · (1 + K_qf·(f - f₀))

where f = ω_pu · f₀.

Assumptions
-----------
1. Balanced three-phase load.
2. Frequency dependence is small and linearised.
3. Load does not contribute to fault current (passive).
"""

# ──────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────

"""
    ZIPLoadParams

| Field  | Unit | Description                                         |
|--------|------|-----------------------------------------------------|
| `P0`   | pu   | Rated active power at nominal voltage               |
| `Q0`   | pu   | Rated reactive power at nominal voltage             |
| `V0`   | pu   | Nominal voltage (= 1.0 pu)                         |
| `a_Z`  | -    | Impedance fraction of P (0–1)                       |
| `a_I`  | -    | Current fraction of P                               |
| `a_P`  | -    | Constant-power fraction of P                        |
| `b_Z`  | -    | Impedance fraction of Q                             |
| `b_I`  | -    | Current fraction of Q                               |
| `b_P`  | -    | Constant-power fraction of Q                        |
| `K_pf` | pu/Hz| Frequency sensitivity of P  (typical 1–2)          |
| `K_qf` | pu/Hz| Frequency sensitivity of Q  (typical -2 to 0)      |
| `f0`   | Hz   | Nominal frequency                                   |
"""
Base.@kwdef struct ZIPLoadParams
    P0  :: Float64 = 1.0
    Q0  :: Float64 = 0.3
    V0  :: Float64 = 1.0
    a_Z :: Float64 = 0.3
    a_I :: Float64 = 0.3
    a_P :: Float64 = 0.4
    b_Z :: Float64 = 0.4
    b_I :: Float64 = 0.3
    b_P :: Float64 = 0.3
    K_pf :: Float64 = 1.5
    K_qf :: Float64 = -1.0
    f0   :: Float64 = 50.0
end

# ──────────────────────────────────────────────
# Component type (algebraic — no states)
# ──────────────────────────────────────────────

# Internal: assert ZIP fractions sum to 1
function _validate_zip(p::ZIPLoadParams)
    @assert abs(p.a_Z + p.a_I + p.a_P - 1.0) < 1e-6 "P fractions (a_Z+a_I+a_P) must sum to 1"
    @assert abs(p.b_Z + p.b_I + p.b_P - 1.0) < 1e-6 "Q fractions (b_Z+b_I+b_P) must sum to 1"
end

"""
    ZIPLoad <: AbstractLoadComponent

Voltage-dependent ZIP load model.  No differential states.

```julia
zp = ZIPLoadParams(P0=1.2, Q0=0.4, a_Z=0.2, a_I=0.3, a_P=0.5,
                   b_Z=0.3, b_I=0.3, b_P=0.4)
zl = ZIPLoad(zp)
(P, Q) = zip_power(zl, 0.95, 1.0)   # V=0.95 pu, ω=1.0 pu
```
"""
struct ZIPLoad <: AbstractLoadComponent
    params :: ZIPLoadParams
    function ZIPLoad(p::ZIPLoadParams)
        _validate_zip(p)
        new(p)
    end
end

states(::ZIPLoad)          = Symbol[]
n_states(::ZIPLoad)        = 0
initialize(::ZIPLoad, _op) = Float64[]
dynamics!(_dx, _x, _p, _t, ::ZIPLoad) = nothing

# ──────────────────────────────────────────────
# Core algebraic map
# ──────────────────────────────────────────────

"""
    zip_power(zl::ZIPLoad, V_pu, ω_pu) → (P, Q)

Compute active and reactive power demand for terminal voltage `V_pu` [pu]
and per-unit frequency `ω_pu`.

Returns a NamedTuple `(P, Q)` in pu.
"""
function zip_power(zl::ZIPLoad, V_pu::Real, ω_pu::Real=1.0)
    p  = zl.params
    vr = V_pu / p.V0
    Δf = (ω_pu - 1.0) * p.f0     # Hz deviation

    P = p.P0 * (p.a_Z * vr^2 + p.a_I * vr + p.a_P) * (1.0 + p.K_pf * Δf)
    Q = p.Q0 * (p.b_Z * vr^2 + p.b_I * vr + p.b_P) * (1.0 + p.K_qf * Δf)
    return (P=P, Q=Q)
end

"""
    outputs(x, p, _t, zl::ZIPLoad) → NamedTuple

Reads `p.V_pu` and `p.ω_pu` (defaults to 1.0 if absent).
"""
function outputs(_x, p, _t, zl::ZIPLoad)
    V   = p.V_pu
    ω   = hasfield(typeof(p), :ω_pu) ? p.ω_pu : 1.0
    return zip_power(zl, V, ω)
end

# ──────────────────────────────────────────────
# Convenience constructors for pure load types
# ──────────────────────────────────────────────

"""
    ConstantPowerLoad(P0, Q0) → ZIPLoad

Pure constant-power load (a_P=b_P=1, others=0).
"""
ConstantPowerLoad(P0::Real, Q0::Real) =
    ZIPLoad(ZIPLoadParams(P0=Float64(P0), Q0=Float64(Q0),
                          a_Z=0.0, a_I=0.0, a_P=1.0,
                          b_Z=0.0, b_I=0.0, b_P=1.0))

"""
    ConstantImpedanceLoad(P0, Q0) → ZIPLoad

Pure constant-impedance load (a_Z=b_Z=1, others=0).
"""
ConstantImpedanceLoad(P0::Real, Q0::Real) =
    ZIPLoad(ZIPLoadParams(P0=Float64(P0), Q0=Float64(Q0),
                          a_Z=1.0, a_I=0.0, a_P=0.0,
                          b_Z=1.0, b_I=0.0, b_P=0.0))
