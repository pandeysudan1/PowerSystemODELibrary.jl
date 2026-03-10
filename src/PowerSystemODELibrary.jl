"""
    PowerSystemODELibrary

A modular Julia library for time-domain simulation of power-system dynamic
models using ODEs, DAEs, and algebraic component maps.

# Subsystems
- **Hydropower**: reservoir, penstock, surge tank, Francis turbine (hill-chart
  and reduced-order), hydro governor with droop/PI
- **Synchronous generation**: classical swing equation (SMIB), 4th/6th-order
  synchronous machine, AVR (IEEE Type-1), PSS (IEEE PSS1A)
- **Loads**: ZIP load (voltage-dependent), induction motor (3rd-order)
- **Frequency control**: single-area LFC, two-area AGC, virtual inertia
  inverter, battery fast frequency response
- **Surrogates**: Neural ODE wrapper, physics-informed surrogate interface,
  ML efficiency surrogate (EtaMLSurrogate)

# Quick start
```julia
using PowerSystemODELibrary

# Run the AGC-SMIB hydro benchmark with a load step at t=5 s
bench = AGCSMIBBenchmark()
eq    = agc_smib_equilibrium(bench.params, 0.9)
x0    = [eq.ω, eq.q_n, eq.g, eq.ξ]

cb    = make_load_step_callback(5.0, p -> (p_L = p.p_L + 0.10,))
sol   = simulate(bench, x0, (0.0, 60.0), (p_L=0.9,); callback=cb)

t, ω  = sol.t, [u[1] for u in sol.u]
m     = frequency_metrics(t, ω)
println("Nadir: ", round(m.nadir_val, digits=4), " pu")
```

# Package organisation
- `src/core/types.jl`           : abstract type hierarchy
- `src/utils/`                  : per-unit, metrics, interpolation
- `src/components/hydro/`       : all hydropower components
- `src/components/generators/`  : machine models, AVR, PSS
- `src/components/loads/`       : ZIP, induction motor
- `src/components/controllers/` : frequency control, BESS, virtual inertia
- `src/benchmarks/`             : self-contained benchmark models
- `src/simulation/simulate.jl`  : simulate, linearize, parameter_sweep, etc.
- `ext/neural_ode.jl`           : optional ML-component extensions
"""
module PowerSystemODELibrary

# ══════════════════════════════════════════════════════════════
# Standard-library imports
# ══════════════════════════════════════════════════════════════
using LinearAlgebra
using Random
using OrdinaryDiffEq
using SciMLBase

# ══════════════════════════════════════════════════════════════
# Core abstract type hierarchy   (must be first)
# ══════════════════════════════════════════════════════════════
include("core/types.jl")

# Re-export the abstract types so user code can dispatch on them
export AbstractDynamicComponent,
       AbstractHydroComponent,
       AbstractGeneratorComponent,
       AbstractLoadComponent,
       AbstractControllerComponent,
       AbstractNetworkComponent,
       AbstractSurrogateComponent

# Re-export the interface fallbacks
export states, n_states, initialize, dynamics!, outputs

# ══════════════════════════════════════════════════════════════
# Utility modules
# ══════════════════════════════════════════════════════════════
include("utils/per_unit.jl")
include("utils/metrics.jl")
include("utils/interpolation.jl")

using .PerUnit
using .Metrics
using .Interpolation

export SystemBase, to_pu, from_pu,
       ω_rad_to_pu, ω_pu_to_rad,
       S_to_pu, P_to_pu, Q_to_pu, V_to_pu, I_to_pu, Z_to_pu,
       n11, Q11, P11, water_starting_time

export nadir, zenith, rocof, settling_time,
       overshoot, undershoot,
       damping_ratio_log_decrement,
       control_effort_l1, control_effort_l2,
       frequency_metrics

export HillChartTable, EfficiencyCurve, PolyEtaSurrogate,
       lookup_eta, poly_eta, build_toy_hillchart

# ══════════════════════════════════════════════════════════════
# Hydropower components
# ══════════════════════════════════════════════════════════════
include("components/hydro/reservoir.jl")
include("components/hydro/penstock.jl")
include("components/hydro/surge_tank.jl")
include("components/hydro/francis_hill_chart.jl")
include("components/hydro/reduced_order_turbine.jl")
include("components/hydro/hydro_governor.jl")

export ReservoirParams, ReservoirMassBalance,
       PenstockParams, RigidPenstock,
       SurgeTankParams, SurgeTank,
       FrancisHillChartParams, FrancisHillChart, turbine_power,
       ReducedOrderTurbineParams, ReducedOrderFrancisTurbine,
       turbine_power_pu,
       HydroGovernorParams, HydroGovernorDroopPI

# ══════════════════════════════════════════════════════════════
# Generator components
# ══════════════════════════════════════════════════════════════
include("components/generators/swing_equation.jl")
include("components/generators/synchronous_machine.jl")
include("components/generators/avr_pss.jl")

export SwingParams, SMIBParams, SwingEquationSMIB,
       smib_electric_power, power_transfer_limit, equilibrium_angle,
       SynMachine4Params, SynchronousMachine4th,
       SynMachine6Params, SynchronousMachine6th,
       AVRParams, AutomaticVoltageRegulator,
       PSSParams, PowerSystemStabilizer

# ══════════════════════════════════════════════════════════════
# Load components
# ══════════════════════════════════════════════════════════════
include("components/loads/zip_load.jl")
include("components/loads/induction_motor.jl")

export ZIPLoadParams, ZIPLoad, zip_power,
       ConstantPowerLoad, ConstantImpedanceLoad,
       InductionMotorParams, InductionMotorLoad, load_torque

# ══════════════════════════════════════════════════════════════
# Controller components
# ══════════════════════════════════════════════════════════════
include("components/controllers/frequency_control.jl")
include("components/controllers/battery_ffr.jl")

export SingleAreaParams, SingleAreaFrequencyModel,
       TwoAreaLFCParams, TwoAreaLFC,
       VirtualInertiaParams, VirtualInertiaInverter,
       BatteryFFRParams, BatteryFFR

# ══════════════════════════════════════════════════════════════
# Benchmarks
# ══════════════════════════════════════════════════════════════
include("benchmarks/agc_smib.jl")

export AGCSMIBParams, AGCSMIBBenchmark, agc_smib_equilibrium

# ══════════════════════════════════════════════════════════════
# Simulation API
# ══════════════════════════════════════════════════════════════
include("simulation/simulate.jl")

export simulate, disturbance!, linearize, small_signal_analysis,
       parameter_sweep, monte_carlo,
       make_load_step_callback, make_fault_callbacks

# ══════════════════════════════════════════════════════════════
# Optional ML extensions (loaded separately in ext/)
# ══════════════════════════════════════════════════════════════
include("../ext/neural_ode.jl")

export NeuralODEComponent, PISSurrogateComponent, EtaMLSurrogate

end # module PowerSystemODELibrary
