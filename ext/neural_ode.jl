"""
    ext/neural_ode.jl — Neural ODE wrapper and physics-informed surrogate interface.

This extension provides:
1. `NeuralODEComponent`  — wraps any callable (neural network, KAN, GP) as a
   dynamic component that satisfies the AbstractDynamicComponent interface.
2. `PISSurrogateComponent` — physics-informed surrogate: adds a structural
   residual term to ensure conservation laws are not violated.
3. `EtaMLSurrogate` — thin wrapper making any (q,ω,g,h) → η callable usable
   as a drop-in for `PolyEtaSurrogate` in turbine models.

Design
------
The library core does not depend on any ML framework.  This ext file is
optional and framework-agnostic:  the `model` field can hold a Flux.Chain,
a Lux model, a simple Julia function, or any callable.

To use with Flux:
    using Flux
    nn = Chain(Dense(4, 32, tanh), Dense(32, 4))
    comp = NeuralODEComponent(nn, [:q, :ω, :g, :h], [:q̇, :ω̇, :ġ, :ḣ])

To use with a polynomial surrogate or KAN:
    kan_eta = (q,ω,g,h) -> some_kan_model([q,ω,g,h])
    eta_wrap = EtaMLSurrogate(kan_eta)
    bench = AGCSMIBBenchmark(AGCSMIBParams(eta_fn=eta_wrap))
"""

# ──────────────────────────────────────────────
# Neural ODE component
# ──────────────────────────────────────────────

"""
    NeuralODEComponent{M} <: AbstractSurrogateComponent

Wraps any callable `model` as a dynamic component.

The model is called as:
    dx_pred = model(x, p_ml, t)

where `p_ml` are the model's own learned parameters (stored separately from
the physical simulation parameters).

# Fields
- `model`        : callable implementing the vector field
- `state_names`  : names of state variables (for documentation / plotting)
- `output_names` : names of the output / derivative variables
- `p_ml`         : model parameters (weights, etc.)
"""
struct NeuralODEComponent{M, P} <: AbstractSurrogateComponent
    model        :: M
    state_names  :: Vector{Symbol}
    output_names :: Vector{Symbol}
    p_ml         :: P
end

"""
    NeuralODEComponent(model, state_names, output_names; p_ml=nothing)
"""
NeuralODEComponent(model, state_names, output_names; p_ml=nothing) =
    NeuralODEComponent(model, state_names, output_names, p_ml)

states(c::NeuralODEComponent)   = c.state_names
n_states(c::NeuralODEComponent) = length(c.state_names)

function initialize(c::NeuralODEComponent, op)
    n = n_states(c)
    return [get(op, s, 0.0) for s in c.state_names] .|> Float64
end

"""
    dynamics!(dx, x, p, t, c::NeuralODEComponent)

Calls `c.model(x, p_ml, t)` and writes result into `dx`.
`p` from the simulation may carry `p.p_ml` to override stored weights.
"""
function dynamics!(dx, x, p, t, c::NeuralODEComponent)
    p_ml = hasfield(typeof(p), :p_ml) ? p.p_ml : c.p_ml
    dx_pred = c.model(x, p_ml, t)
    copyto!(dx, dx_pred)
    return nothing
end

function outputs(x, _p, _t, c::NeuralODEComponent)
    nt = NamedTuple{Tuple(c.state_names)}(Tuple(x))
    return nt
end

# ──────────────────────────────────────────────
# Physics-informed surrogate component
# ──────────────────────────────────────────────

"""
    PISSurrogateComponent{M} <: AbstractSurrogateComponent

Wraps a data-driven model with a physics residual penalty term.

The effective dynamics are:
    dx/dt = model(x, p_ml, t) + α · physics_residual(x, p, t)

where `physics_residual` encodes known conservation laws or structural
constraints (e.g., energy conservation, mass balance).

# Fields
- `model`             : data-driven vector field
- `physics_residual!` : function `(dx_res, x, p, t)` — structural correction
- `α`                 : blending weight (0 = pure data, 1 = full physics)
- `state_names`       : state variable names
"""
struct PISSurrogateComponent{M, F} <: AbstractSurrogateComponent
    model             :: M
    physics_residual! :: F
    α                 :: Float64
    state_names       :: Vector{Symbol}
end

states(c::PISSurrogateComponent)   = c.state_names
n_states(c::PISSurrogateComponent) = length(c.state_names)

initialize(c::PISSurrogateComponent, op) =
    [get(op, s, 0.0) for s in c.state_names] .|> Float64

function dynamics!(dx, x, p, t, c::PISSurrogateComponent)
    p_ml    = hasfield(typeof(p), :p_ml) ? p.p_ml : nothing
    dx_ml   = c.model(x, p_ml, t)
    dx_phys = similar(dx)
    fill!(dx_phys, 0.0)
    c.physics_residual!(dx_phys, x, p, t)
    @. dx = dx_ml + c.α * dx_phys
    return nothing
end

function outputs(x, _p, _t, c::PISSurrogateComponent)
    return NamedTuple{Tuple(c.state_names)}(Tuple(x))
end

# ──────────────────────────────────────────────
# η ML Surrogate (drop-in for turbine efficiency)
# ──────────────────────────────────────────────

"""
    EtaMLSurrogate

Thin wrapper that makes any callable `f(q, ω, g, h) → η` compatible with
the `eta_fn` slot in `ReducedOrderTurbineParams` and `AGCSMIBParams`.

The callable can be a neural network, KAN, Gaussian process, or any function.
Output is clamped to [0.1, 1.0] for physical validity.

# Example — wrapping a Flux network:
```julia
using Flux
nn   = Chain(Dense(4, 16, tanh), Dense(16, 1, sigmoid))
η_fn = EtaMLSurrogate((q,ω,g,h) -> only(nn([q,ω,g,h])) * 0.9 + 0.05)
bench = AGCSMIBBenchmark(AGCSMIBParams(eta_fn=η_fn))
```

# Example — polynomial KAN-like basis:
```julia
η_fn = EtaMLSurrogate((q,ω,g,h) -> 0.92 - 0.15*(q-0.9)^2 - 0.20*(ω-1)^2)
```
"""
struct EtaMLSurrogate{F}
    model :: F
end

# Called as: eta_fn(q, ω, g, h, p_n)
(s::EtaMLSurrogate)(q, ω, g, h, _pn) = clamp(s.model(q, ω, g, h), 0.1, 1.0)
