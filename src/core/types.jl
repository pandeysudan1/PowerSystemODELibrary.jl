"""
    types.jl — Abstract type hierarchy for PowerSystemODELibrary

All component types derive from AbstractDynamicComponent.
The interface every component must implement:
  - states(c)                     → Vector{Symbol}
  - n_states(c)                   → Int
  - initialize(c, op)             → Vector{Float64}
  - dynamics!(dx, x, p, t, c)    → in-place ODE RHS
  - outputs(x, p, t, c)          → NamedTuple of algebraic outputs
"""

# ──────────────────────────────────────────────
# Root abstract type
# ──────────────────────────────────────────────

"""
    AbstractDynamicComponent

Root supertype for every dynamic component in the library.
Subtypes must implement the component interface described in types.jl.
"""
abstract type AbstractDynamicComponent end

# ──────────────────────────────────────────────
# Domain-specific branches
# ──────────────────────────────────────────────

"""
    AbstractHydroComponent <: AbstractDynamicComponent

Hydropower subsystem components: reservoir, penstock, turbine, governor, draft-tube.
"""
abstract type AbstractHydroComponent    <: AbstractDynamicComponent end

"""
    AbstractGeneratorComponent <: AbstractDynamicComponent

Synchronous and inverter-based generation components.
"""
abstract type AbstractGeneratorComponent <: AbstractDynamicComponent end

"""
    AbstractLoadComponent <: AbstractDynamicComponent

Load models: ZIP, induction motor, composite.
"""
abstract type AbstractLoadComponent     <: AbstractDynamicComponent end

"""
    AbstractControllerComponent <: AbstractDynamicComponent

Control systems: governors, AVR, PSS, frequency controllers, AGC.
"""
abstract type AbstractControllerComponent <: AbstractDynamicComponent end

"""
    AbstractNetworkComponent <: AbstractDynamicComponent

Network models: SMIB, AC algebraic bus, DC link, FACTS.
"""
abstract type AbstractNetworkComponent  <: AbstractDynamicComponent end

"""
    AbstractSurrogateComponent <: AbstractDynamicComponent

Data-driven / neural surrogate wrappers (Neural ODE, PINN, KAN interface).
"""
abstract type AbstractSurrogateComponent <: AbstractDynamicComponent end

# ──────────────────────────────────────────────
# Generic interface fallbacks (give informative errors)
# ──────────────────────────────────────────────

"""
    states(c::AbstractDynamicComponent) → Vector{Symbol}

Return the ordered list of state variable names for component `c`.
"""
function states(c::AbstractDynamicComponent)
    error("states() not implemented for $(typeof(c))")
end

"""
    n_states(c::AbstractDynamicComponent) → Int

Return the number of continuous state variables.
"""
n_states(c::AbstractDynamicComponent) = length(states(c))

"""
    initialize(c::AbstractDynamicComponent, op) → Vector{Float64}

Compute an initial state vector consistent with operating point `op`
(a NamedTuple of known steady-state quantities).
"""
function initialize(c::AbstractDynamicComponent, _op)
    error("initialize() not implemented for $(typeof(c))")
end

"""
    dynamics!(dx, x, p, t, c::AbstractDynamicComponent)

In-place ODE/DAE right-hand side. Writes derivatives into `dx`.
`p` carries run-time parameters; may be a plain struct or a ComponentArray.
"""
function dynamics!(_dx, _x, _p, _t, c::AbstractDynamicComponent)
    error("dynamics!() not implemented for $(typeof(c))")
end

"""
    outputs(x, p, t, c::AbstractDynamicComponent) → NamedTuple

Algebraic post-processing: derive observable quantities from the state vector.
"""
function outputs(_x, _p, _t, c::AbstractDynamicComponent)
    error("outputs() not implemented for $(typeof(c))")
end
