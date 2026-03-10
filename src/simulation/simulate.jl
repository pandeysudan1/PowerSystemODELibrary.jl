"""
    simulate.jl — Unified simulation API for PowerSystemODELibrary.

Public API
----------
  simulate(ode_fn, x0, tspan, p; solver, kwargs...)  — raw ODE function
  simulate(component, x0, tspan, p; ...)             — single component
  disturbance!(integrator, x_idx, Δx)               — discrete event
  linearize(ode_fn, x_eq, p, t)                     — numerical Jacobian
  small_signal_analysis(ode_fn, x_eq, p, t)         — eigenvalues + modes
  parameter_sweep(ode_fn, x0, tspan, p_vals; ...)   — multi-run sweep
  monte_carlo(ode_fn, x0, tspan, p, sampler; N, ...) — Monte Carlo ensemble
"""

using OrdinaryDiffEq
using SciMLBase: ContinuousCallback, CallbackSet
using LinearAlgebra

# ──────────────────────────────────────────────
# Core simulate — raw ODE function
# ──────────────────────────────────────────────

"""
    simulate(ode_fn!, x0, tspan, p;
             solver=Tsit5(), saveat=[], reltol=1e-6, abstol=1e-9,
             callback=nothing, kwargs...)
    → ODESolution

Solve a standard in-place ODE  dx/dt = f(dx,x,p,t).

# Arguments
- `ode_fn!`  : in-place ODE function `f!(dx, x, p, t)`
- `x0`       : initial state vector
- `tspan`    : `(t_start, t_end)` tuple
- `p`        : parameter object (struct, NamedTuple, ComponentArray…)
- `solver`   : OrdinaryDiffEq algorithm (default `Tsit5()`)
- `saveat`   : time points to save (empty = adaptive)
- `callback` : `CallbackSet` for events (load steps, faults, etc.)

# Example
```julia
sol = simulate(my_ode!, x0, (0.0, 30.0), params; solver=Rodas5())
```
"""
function simulate(ode_fn!::F, x0::AbstractVector, tspan::Tuple,
                  p=nothing;
                  solver=Tsit5(),
                  saveat=[],
                  reltol=1e-6,
                  abstol=1e-9,
                  callback=nothing,
                  kwargs...) where {F}

    prob = ODEProblem(ode_fn!, float.(x0), float.(tspan), p)

    kw = Dict{Symbol,Any}(:reltol => reltol, :abstol => abstol)
    isempty(saveat) || (kw[:saveat] = saveat)
    isnothing(callback) || (kw[:callback] = callback)
    merge!(kw, Dict(pairs(kwargs)))

    return solve(prob, solver; kw...)
end

# ──────────────────────────────────────────────
# simulate — single AbstractDynamicComponent
# ──────────────────────────────────────────────

"""
    simulate(component::AbstractDynamicComponent, x0, tspan, p; kwargs...)
    → ODESolution

Convenience wrapper: extracts `dynamics!` from the component and calls
the core `simulate`.

`p` is passed through to `dynamics!` unchanged (use a NamedTuple with
all required inputs).

# Example
```julia
bench = AGCSMIBBenchmark()
x0    = initialize(bench, ())
p     = (p_L=0.90,)
sol   = simulate(bench, x0, (0.0, 60.0), p)
```
"""
function simulate(component::AbstractDynamicComponent,
                  x0::AbstractVector, tspan::Tuple, p;
                  kwargs...)
    ode_fn! = (dx, x, p_, t) -> dynamics!(dx, x, p_, t, component)
    return simulate(ode_fn!, x0, tspan, p; kwargs...)
end

# ──────────────────────────────────────────────
# Discrete event: disturbance!
# ──────────────────────────────────────────────

"""
    disturbance!(integrator, x_idx::Int, Δx)

Apply an instantaneous state jump at a discrete event.
Intended for use inside a `DiscreteCallback`.

# Example — load step at t=5 s (via parameter mutation):
```julia
load_step_cb = PresetTimeCallback([5.0], integ -> begin
    integ.p = (p_L = integ.p.p_L + 0.1,)
end)
sol = simulate(bench, x0, (0.0, 60.0), p; callback=load_step_cb)
```
"""
function disturbance!(integrator, x_idx::Int, Δx::Real)
    integrator.u[x_idx] += Δx
end

"""
    make_load_step_callback(t_step, p_builder)

Create a `PresetTimeCallback` that mutates the parameter at `t_step`
by calling `p_builder(old_p) → new_p`.

# Example
```julia
cb = make_load_step_callback(5.0, p -> merge(p, (p_L=p.p_L+0.1,)))
```
"""
function make_load_step_callback(t_step::Real, p_builder::Function)
    affect! = integrator -> (integrator.p = p_builder(integrator.p))
    return ContinuousCallback(
        (u, t, integrator) -> t - t_step,
        affect!;
        affect_neg! = nothing,
        save_positions = (false, true)
    )
end

"""
    make_fault_callbacks(t_on, t_off, p_fault, p_clear)

Create a `CallbackSet` for a fault applied at `t_on` and cleared at `t_off`.
`p_fault` and `p_clear` are parameter objects representing the two states.
"""
function make_fault_callbacks(t_on::Real, t_off::Real, p_fault, p_clear)
    cb_on  = ContinuousCallback(
        (u, t, integrator) -> t - t_on,
        integrator -> (integrator.p = p_fault);
        affect_neg! = nothing, save_positions = (false, true)
    )
    cb_off = ContinuousCallback(
        (u, t, integrator) -> t - t_off,
        integrator -> (integrator.p = p_clear);
        affect_neg! = nothing, save_positions = (false, true)
    )
    return CallbackSet(cb_on, cb_off)
end

# ──────────────────────────────────────────────
# Linearisation — numerical Jacobian
# ──────────────────────────────────────────────

"""
    linearize(ode_fn!, x_eq, p, t=0.0; ε=1e-6) → A::Matrix{Float64}

Compute the state-space Jacobian A = ∂f/∂x at equilibrium point `x_eq`
using central finite differences.

# Arguments
- `ode_fn!` : in-place ODE `f!(dx, x, p, t)`
- `x_eq`    : equilibrium state vector
- `p`       : parameter object
- `t`       : time (default 0)
- `ε`       : perturbation size

# Returns
`A` — n×n state matrix (Jacobian of RHS w.r.t. states).
"""
function linearize(ode_fn!::F, x_eq::AbstractVector, p, t::Real=0.0;
                   ε::Real=1e-6) where {F}
    n = length(x_eq)
    A = zeros(n, n)
    dx_p = zeros(n);  dx_m = zeros(n)
    x_p  = copy(x_eq)
    x_m  = copy(x_eq)

    for j in 1:n
        x_p[j] = x_eq[j] + ε
        x_m[j] = x_eq[j] - ε
        ode_fn!(dx_p, x_p, p, t)
        ode_fn!(dx_m, x_m, p, t)
        A[:, j] .= (dx_p .- dx_m) ./ (2ε)
        x_p[j]  = x_eq[j]
        x_m[j]  = x_eq[j]
    end
    return A
end

# ──────────────────────────────────────────────
# Small-signal analysis
# ──────────────────────────────────────────────

"""
    small_signal_analysis(ode_fn!, x_eq, p, t=0.0;
                          state_names=nothing, ε=1e-6) → NamedTuple

Compute small-signal stability metrics at the equilibrium `x_eq`.

Returns:
- `A`           : state matrix
- `eigenvalues` : complex eigenvalues (sorted by real part)
- `damping`     : damping ratios  ζ = -Re(λ)/|λ|
- `freq_Hz`     : damped natural frequencies [Hz]
- `stable`      : Bool — all eigenvalues have negative real part
- `state_names` : (if provided) Symbol labels for states
"""
function small_signal_analysis(ode_fn!::F, x_eq::AbstractVector, p,
                                t::Real=0.0;
                                state_names=nothing,
                                ε::Real=1e-6) where {F}
    A  = linearize(ode_fn!, x_eq, p, t; ε)
    λ  = eigvals(A)

    # Sort by real part (least stable first)
    λ  = sort(λ; by=real)

    σ  = real.(λ)
    ωd = abs.(imag.(λ))
    mag = abs.(λ)
    ζ  = @. ifelse(mag < 1e-12, 0.0, -σ / mag)
    f_Hz = ωd ./ (2π)

    return (A           = A,
            eigenvalues = λ,
            damping     = ζ,
            freq_Hz     = f_Hz,
            stable      = all(σ .< 0),
            state_names = state_names)
end

# ──────────────────────────────────────────────
# Parameter sweep
# ──────────────────────────────────────────────

"""
    parameter_sweep(ode_fn!, x0, tspan, p_vals;
                    solver=Tsit5(), kwargs...) → Vector{ODESolution}

Run a series of simulations over a collection of parameter objects.

`p_vals` is any iterable of parameter objects (NamedTuples, structs, etc.).

# Example — sweep over droop values:
```julia
sols = parameter_sweep(ode_fn!, x0, (0.0, 60.0),
                       [(p_L=pL,) for pL in 0.8:0.05:1.1])
```
"""
function parameter_sweep(ode_fn!::F, x0::AbstractVector,
                         tspan::Tuple, p_vals;
                         solver=Tsit5(),
                         kwargs...) where {F}
    return [simulate(ode_fn!, x0, tspan, p; solver, kwargs...)
            for p in p_vals]
end

# ──────────────────────────────────────────────
# Monte Carlo ensemble
# ──────────────────────────────────────────────

"""
    monte_carlo(ode_fn!, x0, tspan, p, sampler;
                N=100, solver=Tsit5(), kwargs...)
    → Vector{ODESolution}

Run N Monte Carlo simulations.  `sampler(p, rng)` returns a perturbed
parameter object for each run.

# Example
```julia
using Random
rng = MersenneTwister(42)
sols = monte_carlo(ode_fn!, x0, (0.0, 60.0), p,
                   (p, rng) -> merge(p, (p_L = p.p_L + 0.05*randn(rng),));
                   N=200)
```
"""
function monte_carlo(ode_fn!::F, x0::AbstractVector,
                     tspan::Tuple, p, sampler::G;
                     N::Int=100,
                     seed::Int=42,
                     solver=Tsit5(),
                     kwargs...) where {F, G}
    rng  = _mk_rng(seed)
    sols = Vector{Any}(undef, N)
    for i in 1:N
        p_i     = sampler(p, rng)
        sols[i] = simulate(ode_fn!, x0, tspan, p_i; solver, kwargs...)
    end
    return sols
end

_mk_rng(seed::Int) = MersenneTwister(seed)
