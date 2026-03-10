"""
    metrics.jl — Dynamic performance metrics for power system simulation results.

Functions compute standard metrics from time-series arrays:
  - nadir / zenith (frequency)
  - ROCOF
  - settling time
  - overshoot / undershoot
  - damping ratio from logarithmic decrement
  - control effort (L1/L2 norm of control signal)
"""

module Metrics

export nadir, zenith, rocof, settling_time,
       overshoot, undershoot,
       damping_ratio_log_decrement,
       control_effort_l1, control_effort_l2,
       frequency_metrics

# ──────────────────────────────────────────────
# Basic extrema
# ──────────────────────────────────────────────

"""
    nadir(t, ω; ω_ref=1.0) → (t_nadir, ω_nadir)

Return the time and value of the minimum frequency deviation below `ω_ref`.
Returns `(NaN, NaN)` if frequency never drops below `ω_ref`.
"""
function nadir(t::AbstractVector, ω::AbstractVector; ω_ref::Real=1.0)
    below = findall(x -> x < ω_ref, ω)
    isempty(below) && return (NaN, NaN)
    idx = below[argmin(ω[below])]
    return (t[idx], ω[idx])
end

"""
    zenith(t, ω; ω_ref=1.0) → (t_zenith, ω_zenith)

Return the time and value of the maximum frequency excursion above `ω_ref`.
"""
function zenith(t::AbstractVector, ω::AbstractVector; ω_ref::Real=1.0)
    above = findall(x -> x > ω_ref, ω)
    isempty(above) && return (NaN, NaN)
    idx = above[argmax(ω[above])]
    return (t[idx], ω[idx])
end

# ──────────────────────────────────────────────
# Rate of change of frequency
# ──────────────────────────────────────────────

"""
    rocof(t, ω; window=nothing) → Vector{Float64}

Compute ROCOF = dω/dt at every time step using central differences.
If `window` (an integer number of points) is given, use a moving-average
finite-difference over that window for noise rejection.

Units: [pu/s] if ω is in per-unit, or [Hz/s] if ω is in Hz.
"""
function rocof(t::AbstractVector, ω::AbstractVector; window::Union{Int,Nothing}=nothing)
    n  = length(t)
    df = similar(ω, Float64)

    # Central differences (forward/backward at boundaries)
    for i in 1:n
        i1 = max(1, i-1)
        i2 = min(n, i+1)
        df[i] = (ω[i2] - ω[i1]) / (t[i2] - t[i1])
    end

    isnothing(window) && return df

    # Moving-average smoothing
    hw    = window ÷ 2
    smooth = similar(df)
    for i in 1:n
        i1 = max(1, i - hw)
        i2 = min(n, i + hw)
        smooth[i] = mean(df[i1:i2])
    end
    return smooth
end

# ──────────────────────────────────────────────
# Settling time
# ──────────────────────────────────────────────

"""
    settling_time(t, y; y_ref=nothing, tol=0.02) → Float64

Return the first time after which |y(t) - y_ref| ≤ tol·|y_ref| permanently.
`y_ref` defaults to the last value of `y` (steady-state assumption).
Returns `NaN` if the signal never settles within the simulation window.

The 2% band (`tol=0.02`) is the standard IEEE definition.
"""
function settling_time(t::AbstractVector, y::AbstractVector;
                       y_ref::Union{Nothing,Real}=nothing,
                       tol::Real=0.02)
    yref = isnothing(y_ref) ? y[end] : y_ref
    band = abs(tol * yref)
    band == 0.0 && (band = tol)   # guard against zero reference

    # Walk backwards: find last index outside the band
    n = length(t)
    last_outside = 0
    for i in n:-1:1
        if abs(y[i] - yref) > band
            last_outside = i
            break
        end
    end

    last_outside == 0  && return t[1]   # always within band
    last_outside == n  && return NaN    # never settles
    return t[last_outside + 1]
end

# ──────────────────────────────────────────────
# Overshoot / undershoot
# ──────────────────────────────────────────────

"""
    overshoot(t, y; y_ref=nothing) → Float64

Maximum fractional overshoot above `y_ref` (positive values only).
Returns 0 if no overshoot occurs.
"""
function overshoot(t::AbstractVector, y::AbstractVector;
                   y_ref::Union{Nothing,Real}=nothing)
    yref = isnothing(y_ref) ? y[end] : y_ref
    maxval = maximum(y)
    maxval <= yref && return 0.0
    return (maxval - yref) / abs(yref)
end

"""
    undershoot(t, y; y_ref=nothing) → Float64

Maximum fractional undershoot below `y_ref` (positive values indicate undershoot).
"""
function undershoot(t::AbstractVector, y::AbstractVector;
                    y_ref::Union{Nothing,Real}=nothing)
    yref = isnothing(y_ref) ? y[end] : y_ref
    minval = minimum(y)
    minval >= yref && return 0.0
    return (yref - minval) / abs(yref)
end

# ──────────────────────────────────────────────
# Damping ratio via logarithmic decrement
# ──────────────────────────────────────────────

"""
    damping_ratio_log_decrement(peaks) → (ζ, ω_d)

Estimate the damping ratio ζ and damped natural frequency ω_d from a
vector of successive oscillation peak values (same sign).

Uses the multi-cycle logarithmic decrement:
    δ = (1/N) · ln(x₁/x_{N+1})
    ζ = δ / √(4π² + δ²)

Returns `(NaN, NaN)` if fewer than two peaks are provided.
"""
function damping_ratio_log_decrement(peaks::AbstractVector, T_peaks::AbstractVector)
    length(peaks) < 2 && return (NaN, NaN)
    N  = length(peaks) - 1
    δ  = (1.0 / N) * log(abs(peaks[1]) / abs(peaks[end]))
    ζ  = δ / sqrt(4π^2 + δ^2)
    ω_d = 2π / mean(diff(T_peaks))  # average period → damped frequency
    return (ζ, ω_d)
end

# ──────────────────────────────────────────────
# Control effort
# ──────────────────────────────────────────────

"""
    control_effort_l1(t, u) → Float64

L1 control effort: ∫|u(t)|dt approximated by trapezoidal rule.
"""
function control_effort_l1(t::AbstractVector, u::AbstractVector)
    n = length(t)
    s = 0.0
    for i in 2:n
        s += 0.5 * (abs(u[i]) + abs(u[i-1])) * (t[i] - t[i-1])
    end
    return s
end

"""
    control_effort_l2(t, u) → Float64

L2 control effort: √(∫u(t)²dt) approximated by trapezoidal rule.
"""
function control_effort_l2(t::AbstractVector, u::AbstractVector)
    n = length(t)
    s = 0.0
    for i in 2:n
        s += 0.5 * (u[i]^2 + u[i-1]^2) * (t[i] - t[i-1])
    end
    return sqrt(s)
end

# ──────────────────────────────────────────────
# Convenience bundle for frequency simulations
# ──────────────────────────────────────────────

"""
    frequency_metrics(t, ω; ω_ref=1.0, tol=0.02) → NamedTuple

Compute the standard frequency-response metrics in one call.

Returns:
- `nadir_val`     : minimum ω value
- `nadir_time`    : time of nadir
- `zenith_val`    : maximum ω value
- `zenith_time`   : time of zenith
- `rocof_max`     : peak |dω/dt| [pu/s]
- `settling`      : settling time [s] to ±2% of ω_ref
"""
function frequency_metrics(t::AbstractVector, ω::AbstractVector;
                            ω_ref::Real=1.0, tol::Real=0.02)
    t_nad, ω_nad = nadir(t, ω; ω_ref)
    t_zen, ω_zen = zenith(t, ω; ω_ref)
    df           = rocof(t, ω)
    roc_max      = maximum(abs.(df))
    t_settle     = settling_time(t, ω; y_ref=ω_ref, tol)
    return (nadir_val   = ω_nad,
            nadir_time  = t_nad,
            zenith_val  = ω_zen,
            zenith_time = t_zen,
            rocof_max   = roc_max,
            settling    = t_settle)
end

# ──────────────────────────────────────────────
# Internal helper
# ──────────────────────────────────────────────
mean(v::AbstractVector) = sum(v) / length(v)

end # module Metrics
