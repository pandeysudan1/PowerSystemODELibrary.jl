"""
    frequency_control.jl — Single-area and two-area LFC/AGC models.

Models
------
1. SingleAreaFrequencyModel — SMIB-like aggregate with governor + load
2. TwoAreaLFC               — two interconnected control areas with tie-line
3. VirtualInertiaInverter   — grid-forming inverter with virtual inertia

All use per-unit frequency (ω_pu = 1 at nominal).

Reference: Kundur §9, IEEE Std 1110.
"""

# ══════════════════════════════════════════════════════════════
# 1. SINGLE-AREA FREQUENCY MODEL
# ══════════════════════════════════════════════════════════════

"""
    SingleAreaParams

| Field  | Unit | Description                                          |
|--------|------|------------------------------------------------------|
| `M`    | s    | Aggregate inertia (= 2H) [s]                         |
| `D`    | pu   | Load damping coefficient                             |
| `R`    | pu   | Governor droop                                       |
| `T_g`  | s    | Governor time constant                               |
| `T_ch` | s    | Turbine / steam-chest time constant                  |
| `p_L0` | pu   | Nominal load                                         |
"""
Base.@kwdef struct SingleAreaParams
    M    :: Float64 = 12.0   # 2H for a hydro-dominated system
    D    :: Float64 = 1.5
    R    :: Float64 = 0.05
    T_g  :: Float64 = 0.2
    T_ch :: Float64 = 0.5
    p_L0 :: Float64 = 1.0
end

"""
    SingleAreaFrequencyModel <: AbstractControllerComponent

Aggregate single-area frequency dynamics with simplified governor+turbine.

States: `[Δω, ΔP_gov, ΔP_m]`
- Δω     : frequency deviation [pu]
- ΔP_gov : governor valve position deviation [pu]
- ΔP_m   : mechanical power deviation [pu]

```julia
sa  = SingleAreaFrequencyModel(SingleAreaParams(M=12.0, D=1.5))
x0  = initialize(sa, ())
```
"""
struct SingleAreaFrequencyModel <: AbstractControllerComponent
    params :: SingleAreaParams
end

states(::SingleAreaFrequencyModel)   = [:Δω, :ΔP_gov, :ΔP_m]
n_states(::SingleAreaFrequencyModel) = 3
initialize(::SingleAreaFrequencyModel, _op) = [0.0, 0.0, 0.0]

"""
    dynamics!(dx, x, p, _t, sa::SingleAreaFrequencyModel)

Input `p`:
- `p.ΔP_L`  : load step disturbance [pu]
- `p.ΔP_ref` : AGC area control error correction [pu]  (optional)
"""
function dynamics!(dx, x, p, _t, sa::SingleAreaFrequencyModel)
    sp     = sa.params
    Δω     = x[1];  ΔP_gov = x[2];  ΔP_m = x[3]
    ΔP_L   = p.ΔP_L
    ΔP_ref = hasfield(typeof(p), :ΔP_ref) ? p.ΔP_ref : 0.0

    dx[1] = (ΔP_m - ΔP_L - sp.D * Δω) / sp.M
    dx[2] = (-Δω / sp.R + ΔP_ref - ΔP_gov) / sp.T_g
    dx[3] = (ΔP_gov - ΔP_m) / sp.T_ch
    return nothing
end

function outputs(x, _p, _t, ::SingleAreaFrequencyModel)
    return (Δω=x[1], ΔP_gov=x[2], ΔP_m=x[3],
            ω_pu=1.0 + x[1])
end

# ══════════════════════════════════════════════════════════════
# 2. TWO-AREA LFC / AGC
# ══════════════════════════════════════════════════════════════

"""
    TwoAreaLFCParams

Parameters for a two-area LFC system.

| Field   | Unit  | Description                             |
|---------|-------|-----------------------------------------|
| `M1,M2` | s     | Inertia of area 1 and 2                 |
| `D1,D2` | pu    | Damping of area 1 and 2                 |
| `R1,R2` | pu    | Droop of area 1 and 2                   |
| `T_g1`  | s     | Governor time constant, area 1          |
| `T_g2`  | s     | Governor time constant, area 2          |
| `T_ch1` | s     | Turbine time constant, area 1           |
| `T_ch2` | s     | Turbine time constant, area 2           |
| `T_12`  | pu/rad| Tie-line synchronising coefficient      |
| `B1,B2` | pu    | Frequency bias factor (≈ D + 1/R)       |
| `K_I1`  | pu/s  | ACE integrator gain, area 1             |
| `K_I2`  | pu/s  | ACE integrator gain, area 2             |
"""
Base.@kwdef struct TwoAreaLFCParams
    M1   :: Float64 = 12.0
    M2   :: Float64 = 10.0
    D1   :: Float64 = 1.5
    D2   :: Float64 = 1.5
    R1   :: Float64 = 0.05
    R2   :: Float64 = 0.05
    T_g1 :: Float64 = 0.2
    T_g2 :: Float64 = 0.2
    T_ch1 :: Float64 = 0.5
    T_ch2 :: Float64 = 0.5
    T_12 :: Float64 = 0.2
    B1   :: Float64 = 21.5
    B2   :: Float64 = 21.5
    K_I1 :: Float64 = 0.3
    K_I2 :: Float64 = 0.3
end

"""
    TwoAreaLFC <: AbstractControllerComponent

Two-area load-frequency control / AGC model with tie-line power flow.

States: `[Δω1, ΔP_g1, ΔP_m1, Δω2, ΔP_g2, ΔP_m2, ΔP_tie, ξ1, ξ2]`
- Δω1, Δω2   : frequency deviations in area 1 and 2
- ΔP_g1, ΔP_g2 : governor output deviations
- ΔP_m1, ΔP_m2 : mechanical power deviations
- ΔP_tie      : tie-line power deviation (area 1 → area 2)
- ξ1, ξ2     : ACE integral states
"""
struct TwoAreaLFC <: AbstractControllerComponent
    params :: TwoAreaLFCParams
end

states(::TwoAreaLFC)   = [:Δω1, :ΔP_g1, :ΔP_m1,
                           :Δω2, :ΔP_g2, :ΔP_m2,
                           :ΔP_tie, :ξ1, :ξ2]
n_states(::TwoAreaLFC) = 9
initialize(::TwoAreaLFC, _op) = zeros(9)

"""
    dynamics!(dx, x, p, _t, lfc::TwoAreaLFC)

Inputs via `p`:
- `p.ΔP_L1` : load disturbance in area 1 [pu]
- `p.ΔP_L2` : load disturbance in area 2 [pu]
"""
function dynamics!(dx, x, p, _t, lfc::TwoAreaLFC)
    tp = lfc.params
    Δω1=x[1]; ΔP_g1=x[2]; ΔP_m1=x[3]
    Δω2=x[4]; ΔP_g2=x[5]; ΔP_m2=x[6]
    ΔP_tie=x[7]; ξ1=x[8]; ξ2=x[9]

    ΔP_L1 = p.ΔP_L1;  ΔP_L2 = p.ΔP_L2

    # ACE signals
    ACE1 = tp.B1 * Δω1 + ΔP_tie
    ACE2 = tp.B2 * Δω2 - ΔP_tie

    # AGC corrections
    ΔP_ref1 = -tp.K_I1 * ξ1
    ΔP_ref2 = -tp.K_I2 * ξ2

    # Area 1
    dx[1] = (ΔP_m1 - ΔP_L1 - tp.D1 * Δω1 - ΔP_tie) / tp.M1
    dx[2] = (-Δω1 / tp.R1 + ΔP_ref1 - ΔP_g1) / tp.T_g1
    dx[3] = (ΔP_g1 - ΔP_m1) / tp.T_ch1

    # Area 2
    dx[4] = (ΔP_m2 - ΔP_L2 - tp.D2 * Δω2 + ΔP_tie) / tp.M2
    dx[5] = (-Δω2 / tp.R2 + ΔP_ref2 - ΔP_g2) / tp.T_g2
    dx[6] = (ΔP_g2 - ΔP_m2) / tp.T_ch2

    # Tie-line
    dx[7] = 2π * tp.T_12 * (Δω1 - Δω2)

    # ACE integrators
    dx[8] = ACE1
    dx[9] = ACE2

    return nothing
end

function outputs(x, _p, _t, ::TwoAreaLFC)
    return (Δω1=x[1], ΔP_m1=x[3], Δω2=x[4], ΔP_m2=x[6],
            ΔP_tie=x[7], ω1_pu=1.0+x[1], ω2_pu=1.0+x[4])
end

# ══════════════════════════════════════════════════════════════
# 3. VIRTUAL INERTIA INVERTER
# ══════════════════════════════════════════════════════════════

"""
    VirtualInertiaParams

| Field  | Unit | Description                                       |
|--------|------|---------------------------------------------------|
| `M_v`  | s    | Virtual inertia constant (emulated H)             |
| `D_v`  | pu   | Virtual damping (droop gain)                      |
| `T_f`  | s    | Frequency measurement filter time constant        |
| `P_max`| pu   | Inverter active power limit                       |
| `P0`   | pu   | Scheduled power output                            |
"""
Base.@kwdef struct VirtualInertiaParams
    M_v  :: Float64 = 4.0    # s (virtual inertia, can be set > physical H)
    D_v  :: Float64 = 20.0   # pu
    T_f  :: Float64 = 0.02   # s  (frequency filter)
    P_max :: Float64 = 1.0
    P0   :: Float64 = 0.0    # scheduled output
end

"""
    VirtualInertiaInverter <: AbstractControllerComponent

Grid-forming inverter with virtual synchronous machine (VSM) control.

States: `[ω_v, ω_f]`
- `ω_v` : virtual rotor speed [pu]
- `ω_f` : filtered measured grid frequency [pu]

The inverter injects:
    P_inj = clamp(P0 + D_v·(1 - ω_f) + M_v·dω_v/dt, 0, P_max)

```julia
vii = VirtualInertiaInverter(VirtualInertiaParams(M_v=4.0, D_v=20.0))
x0  = initialize(vii, ())
```
"""
struct VirtualInertiaInverter <: AbstractControllerComponent
    params :: VirtualInertiaParams
end

states(::VirtualInertiaInverter)   = [:ω_v, :ω_f]
n_states(::VirtualInertiaInverter) = 2
initialize(::VirtualInertiaInverter, _op) = [1.0, 1.0]

"""
    dynamics!(dx, x, p, _t, vii::VirtualInertiaInverter)

Input: `p.ω_grid` — measured grid frequency [pu]
"""
function dynamics!(dx, x, p, _t, vii::VirtualInertiaInverter)
    vp    = vii.params
    ω_v   = x[1];  ω_f = x[2]
    ω_grid = p.ω_grid

    # Frequency filter
    dx[2] = (ω_grid - ω_f) / vp.T_f

    # Virtual swing equation (self-synchronising)
    P_mech = vp.P0 + vp.D_v * (1.0 - ω_f)
    P_inj  = clamp(P_mech, 0.0, vp.P_max)
    dx[1]  = (P_inj - vp.D_v * (ω_v - 1.0)) / vp.M_v

    return nothing
end

"""
    outputs(x, p, _t, vii::VirtualInertiaInverter) → NamedTuple

Returns `(ω_v, ω_f, P_inj)`.
"""
function outputs(x, p, _t, vii::VirtualInertiaInverter)
    vp    = vii.params
    ω_v   = x[1];  ω_f = x[2]
    P_inj = clamp(vp.P0 + vp.D_v * (1.0 - ω_f), 0.0, vp.P_max)
    return (ω_v=ω_v, ω_f=ω_f, P_inj=P_inj)
end
