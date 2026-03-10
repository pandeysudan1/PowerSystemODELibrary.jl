"""
    per_unit.jl — Per-unit conversion helpers and turbine reduced variables.

Conventions
-----------
- Base quantities:  S_base [MVA], V_base [kV], ω_base = 2π·f₀ [rad/s]
- Per-unit values are dimensionless ratios relative to the base.

Turbine reduced variables (IEC / Hill-chart convention)
-------------------------------------------------------
    n₁₁ = n·D / √H       [rpm·m / √m]
    Q₁₁ = Q / (D²·√H)    [m³/s / (m²·√m)]
    P₁₁ = P / (D²·H^{3/2}) [W / (m²·m^{3/2})]
where:
    n  = rotational speed [rpm]
    D  = runner diameter [m]
    H  = net head [m]
    Q  = volumetric flow [m³/s]
"""

module PerUnit

export SystemBase, to_pu, from_pu,
       n11, Q11, P11,
       ω_rad_to_pu, ω_pu_to_rad,
       S_to_pu, P_to_pu, Q_to_pu, V_to_pu, I_to_pu, Z_to_pu

# ──────────────────────────────────────────────
# System base
# ──────────────────────────────────────────────

"""
    SystemBase(S_base, V_base, f₀)

Electrical system base quantities.
- `S_base` : three-phase apparent power base [MVA]
- `V_base` : line-to-line voltage base [kV]
- `f₀`     : nominal frequency [Hz]  (default 50)

Derived:
- `Z_base = V_base² / S_base`  [Ω (using kV, MVA → Ω directly)]
- `I_base = S_base / (√3 · V_base)` [kA]
- `ω_base = 2π·f₀` [rad/s]
"""
struct SystemBase
    S_base :: Float64   # MVA
    V_base :: Float64   # kV
    f₀     :: Float64   # Hz
    Z_base :: Float64   # Ω
    I_base :: Float64   # kA
    ω_base :: Float64   # rad/s
end

function SystemBase(S_base::Real, V_base::Real, f₀::Real = 50.0)
    Z_base = V_base^2 / S_base          # kV² / MVA = Ω
    I_base = S_base / (sqrt(3) * V_base) # MVA / (√3·kV) = kA
    ω_base = 2π * f₀
    SystemBase(Float64(S_base), Float64(V_base), Float64(f₀),
               Z_base, I_base, ω_base)
end

# ──────────────────────────────────────────────
# Generic per-unit helpers
# ──────────────────────────────────────────────

"""Convert real power [MW] to per-unit."""
P_to_pu(P_MW, base::SystemBase) = P_MW / base.S_base

"""Convert reactive power [MVAr] to per-unit."""
Q_to_pu(Q_MVAr, base::SystemBase) = Q_MVAr / base.S_base

"""Convert apparent power [MVA] to per-unit."""
S_to_pu(S_MVA, base::SystemBase) = S_MVA / base.S_base

"""Convert line-to-line voltage [kV] to per-unit."""
V_to_pu(V_kV, base::SystemBase) = V_kV / base.V_base

"""Convert current [kA] to per-unit."""
I_to_pu(I_kA, base::SystemBase) = I_kA / base.I_base

"""Convert impedance [Ω] to per-unit."""
Z_to_pu(Z_ohm, base::SystemBase) = Z_ohm / base.Z_base

"""Convert angular frequency [rad/s] to per-unit (ωpu = ω/ω_base)."""
ω_rad_to_pu(ω, base::SystemBase) = ω / base.ω_base

"""Convert per-unit frequency to [rad/s]."""
ω_pu_to_rad(ωpu, base::SystemBase) = ωpu * base.ω_base

"""
    to_pu(val, base_quantity)

Generic dimensionless ratio helper.
"""
to_pu(val, base_quantity) = val / base_quantity

"""
    from_pu(val_pu, base_quantity)

Convert from per-unit back to SI/engineering units.
"""
from_pu(val_pu, base_quantity) = val_pu * base_quantity

# ──────────────────────────────────────────────
# Turbine reduced (unit) variables — hill-chart convention
# ──────────────────────────────────────────────

"""
    n11(n_rpm, D_m, H_m) → n₁₁ [rpm·m^{1/2}]

Unit speed (reduced speed):  n₁₁ = n·D / √H

# Arguments
- `n_rpm` : runner speed [rpm]
- `D_m`   : runner diameter [m]
- `H_m`   : net head [m]
"""
n11(n_rpm::Real, D_m::Real, H_m::Real) = n_rpm * D_m / sqrt(H_m)

"""
    Q11(Q_m3s, D_m, H_m) → Q₁₁ [m^{1/2}]

Unit discharge (reduced flow):  Q₁₁ = Q / (D²·√H)

# Arguments
- `Q_m3s` : volumetric flow [m³/s]
- `D_m`   : runner diameter [m]
- `H_m`   : net head [m]
"""
Q11(Q_m3s::Real, D_m::Real, H_m::Real) = Q_m3s / (D_m^2 * sqrt(H_m))

"""
    P11(P_W, D_m, H_m) → P₁₁

Unit power:  P₁₁ = P / (D²·H^{3/2})

# Arguments
- `P_W`  : shaft power [W]
- `D_m`  : runner diameter [m]
- `H_m`  : net head [m]
"""
P11(P_W::Real, D_m::Real, H_m::Real) = P_W / (D_m^2 * H_m^1.5)

end # module PerUnit
