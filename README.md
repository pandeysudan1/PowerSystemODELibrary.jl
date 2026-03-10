# PowerSystemODELibrary.jl

A production-quality, modular Julia library for **time-domain simulation of
power-system dynamic models** using ODEs, DAEs, and algebraic component maps.

```
┌─────────────────────────────────────────────────────────┐
│          PowerSystemODELibrary.jl  v0.1.0              │
│                                                         │
│  Hydropower · Generators · Loads · Frequency Control   │
│  + Neural ODE / Physics-Informed Surrogate Interface   │
└─────────────────────────────────────────────────────────┘
```

---

## Features

| Subsystem | Implemented Components |
|-----------|----------------------|
| **Hydropower** | `ReservoirMassBalance`, `RigidPenstock`, `SurgeTank`, `FrancisHillChart`, `ReducedOrderFrancisTurbine`, `HydroGovernorDroopPI` |
| **Generators** | `SwingEquationSMIB`, `SynchronousMachine4th`, `SynchronousMachine6th`, `AutomaticVoltageRegulator`, `PowerSystemStabilizer` |
| **Loads** | `ZIPLoad`, `InductionMotorLoad` |
| **Frequency Control** | `SingleAreaFrequencyModel`, `TwoAreaLFC`, `VirtualInertiaInverter`, `BatteryFFR` |
| **Benchmarks** | `AGCSMIBBenchmark` (4-state, fully coupled, anti-windup) |
| **Surrogates** | `NeuralODEComponent`, `PISSurrogateComponent`, `EtaMLSurrogate` |
| **Utilities** | Per-unit conversion, hill-chart interpolation, dynamic metrics |

---

## Installation

This package is not registered. Install directly from source:

```julia
# Option A — from a local clone
using Pkg
Pkg.develop(path="path/to/PowerSystemODELibrary.jl")

# Option B — activate the package environment
cd("path/to/PowerSystemODELibrary.jl")
using Pkg; Pkg.activate("."); Pkg.instantiate()
```

**Julia version:** ≥ 1.9 required.

---

## Quick Start

### 30-second example — AGC-SMIB hydro benchmark

```julia
using PowerSystemODELibrary

# Build the 4-state AGC-SMIB hydro benchmark
bench = AGCSMIBBenchmark()                        # default parameters

# Find the steady-state equilibrium at 90% load
eq = agc_smib_equilibrium(bench.params, 0.90)
x0 = [eq.ω, eq.q_n, eq.g, eq.ξ]

# Apply a 10% load step at t = 5 s
cb  = make_load_step_callback(5.0, p -> (p_L = p.p_L + 0.10,))

# Simulate 120 seconds
sol = simulate(bench, x0, (0.0, 120.0), (p_L=0.90,);
               solver=Tsit5(), saveat=0.1, callback=cb)

# Extract frequency and compute metrics
t = sol.t
ω = [u[1] for u in sol.u]
m = frequency_metrics(t, ω)

println("Nadir:    $(round(m.nadir_val,   digits=4)) pu")
println("ROCOF:    $(round(m.rocof_max,   digits=4)) pu/s")
println("Settling: $(round(m.settling,    digits=1)) s")
```

### Swapping the turbine efficiency model

```julia
# Polynomial surrogate (default — fast, no external data)
bench1 = AGCSMIBBenchmark(AGCSMIBParams(eta_fn=PolyEtaSurrogate()))

# Bilinear hill-chart (toy data, no CSV needed)
bench2 = AGCSMIBBenchmark(AGCSMIBParams(eta_fn=build_toy_hillchart()))

# Any callable — Neural network, KAN, GP, …
η_ml   = EtaMLSurrogate((q, ω, g, h) -> 0.92 - 0.15*(q - 0.9)^2)
bench3 = AGCSMIBBenchmark(AGCSMIBParams(eta_fn=η_ml))
```

---

## Architecture

### Abstract Type Hierarchy

```
AbstractDynamicComponent
├── AbstractHydroComponent
│   ├── ReservoirMassBalance
│   ├── RigidPenstock
│   ├── SurgeTank
│   ├── FrancisHillChart         (algebraic, 0 states)
│   ├── ReducedOrderFrancisTurbine
│   └── AGCSMIBBenchmark         (self-contained benchmark)
├── AbstractGeneratorComponent
│   ├── SwingEquationSMIB
│   ├── SynchronousMachine4th
│   └── SynchronousMachine6th
├── AbstractLoadComponent
│   ├── ZIPLoad                  (algebraic, 0 states)
│   └── InductionMotorLoad
├── AbstractControllerComponent
│   ├── HydroGovernorDroopPI
│   ├── AutomaticVoltageRegulator
│   ├── PowerSystemStabilizer
│   ├── SingleAreaFrequencyModel
│   ├── TwoAreaLFC
│   ├── VirtualInertiaInverter
│   └── BatteryFFR
└── AbstractSurrogateComponent
    ├── NeuralODEComponent
    └── PISSurrogateComponent
```

### Component Interface

Every component implements four methods:

```julia
states(c)                    # → Vector{Symbol}    state variable names
initialize(c, op)            # → Vector{Float64}   initial conditions
dynamics!(dx, x, p, t, c)   # in-place ODE RHS
outputs(x, p, t, c)         # → NamedTuple        algebraic post-processing
```

### Simulation API

```julia
# Solve any component or ODE function
sol = simulate(component, x0, tspan, p; solver=Tsit5(), callback=nothing)
sol = simulate(ode_fn!,   x0, tspan, p; solver=Rodas4())

# Linearisation and small-signal analysis
A   = linearize(ode_fn!, x_eq, p)
ssa = small_signal_analysis(ode_fn!, x_eq, p; state_names=states(c))
# → (A, eigenvalues, damping, freq_Hz, stable)

# Parameter sweep (returns Vector of solutions)
sols = parameter_sweep(ode_fn!, x0, tspan, p_vals)

# Monte Carlo ensemble
sols = monte_carlo(ode_fn!, x0, tspan, p, sampler; N=200, seed=42)

# Event callbacks
cb = make_load_step_callback(t_step, p -> merge(p, (p_L=p.p_L+ΔP,)))
cb = make_fault_callbacks(t_on, t_off, p_fault, p_normal)
disturbance!(integrator, state_idx, Δx)   # inside DiscreteCallback
```

---

## Package Structure

```
PowerSystemODELibrary.jl/
├── Project.toml
├── README.md
├── src/
│   ├── PowerSystemODELibrary.jl      ← main module
│   ├── core/
│   │   └── types.jl                  ← abstract type hierarchy + interface
│   ├── utils/
│   │   ├── per_unit.jl               ← per-unit conversion, turbine reduced vars
│   │   ├── metrics.jl                ← nadir, ROCOF, settling, damping ratio…
│   │   └── interpolation.jl          ← HillChartTable, EfficiencyCurve, PolyEta
│   ├── components/
│   │   ├── hydro/
│   │   │   ├── reservoir.jl
│   │   │   ├── penstock.jl
│   │   │   ├── surge_tank.jl
│   │   │   ├── francis_hill_chart.jl
│   │   │   ├── reduced_order_turbine.jl
│   │   │   └── hydro_governor.jl
│   │   ├── generators/
│   │   │   ├── swing_equation.jl
│   │   │   ├── synchronous_machine.jl
│   │   │   └── avr_pss.jl
│   │   ├── loads/
│   │   │   ├── zip_load.jl
│   │   │   └── induction_motor.jl
│   │   └── controllers/
│   │       ├── frequency_control.jl
│   │       └── battery_ffr.jl
│   ├── benchmarks/
│   │   └── agc_smib.jl               ← AGC-SMIB 4-state benchmark
│   └── simulation/
│       └── simulate.jl               ← simulate, linearize, sweep, MC
├── ext/
│   └── neural_ode.jl                 ← NeuralODE, PINN, EtaMLSurrogate
├── test/
│   └── runtests.jl                   ← 30+ unit and integration tests
├── examples/
│   ├── 01_hydro_load_step_agc.jl
│   ├── 02_smib_disturbance.jl
│   ├── 03_two_area_lfc.jl
│   ├── 04_induction_motor_recovery.jl
│   └── 05_battery_ffr.jl
└── docs/
    └── models.md                     ← full mathematical reference
```

---

## Examples

| Script | Description |
|--------|-------------|
| `examples/01_hydro_load_step_agc.jl` | Hydro AGC-SMIB load step; compares polynomial, hill-chart, and Gaussian η |
| `examples/02_smib_disturbance.jl` | SMIB three-phase fault; sweeps fault clearing time to find CCT |
| `examples/03_two_area_lfc.jl` | Two-area LFC/AGC; compares droop-only vs. integral AGC |
| `examples/04_induction_motor_recovery.jl` | Deep voltage sag recovery; fan vs. constant-torque load |
| `examples/05_battery_ffr.jl` | Battery FFR after generation trip; nadir vs. droop gain K_f sweep |

---

## Utility Reference

### Per-unit conversion

```julia
base = SystemBase(100.0, 230.0, 50.0)   # S_base [MVA], V_base [kV], f₀ [Hz]
P_to_pu(50.0, base)                     # 50 MW → 0.5 pu
ω_rad_to_pu(2π*50, base)               # → 1.0 pu
n11(300.0, 1.8, 300.0)                 # unit speed [rpm·m^{0.5}]
```

### Dynamic metrics

```julia
m = frequency_metrics(t, ω)
# m.nadir_val, m.nadir_time, m.zenith_val, m.rocof_max, m.settling

damping_ratio_log_decrement(peaks, T_peaks)   # ζ from log-decrement
control_effort_l1(t, u)                        # ∫|u|dt
```

### Hill-chart interpolation

```julia
chart = build_toy_hillchart()                  # 7×7 synthetic Francis chart
η = lookup_eta(chart, 35.0, 0.18)             # bilinear lookup

s = PolyEtaSurrogate(η_bep=0.92, q_bep=0.9)
η = poly_eta(s, 0.9, 1.0, 0.9, 1.0, 1.0)
```

---

## Running Tests

```julia
using Pkg
Pkg.test("PowerSystemODELibrary")
```

The test suite covers:
- All individual components (unit tests)
- Integration: hydro governor + turbine + swing (load step)
- Integration: Battery FFR after generation loss
- Integration: Induction motor voltage recovery
- Simulation API: `linearize`, `small_signal_analysis`, `parameter_sweep`
- Surrogate API: `EtaMLSurrogate`, `NeuralODEComponent`

---

## Design Principles

1. **Compositionality** — each component is an independent Julia type with
   a consistent 4-method interface. Components are composed by writing a
   coupled ODE that calls their `dynamics!` methods.

2. **Swappable models** — efficiency functions, surrogate models, and solver
   algorithms are all hot-swappable via multiple dispatch or constructor
   arguments, without changing the simulation loop.

3. **No magic** — parameters are explicit typed structs. State ordering is
   documented. No hidden global state.

4. **Solver-agnostic** — the library wraps `OrdinaryDiffEq.jl`; any
   compatible solver (`Tsit5`, `Rodas4`, `Rodas5`, `CVODE_BDF`, …) works.

5. **Extension-friendly** — ML surrogates live in `ext/` and depend only on
   the public interface, so the core has no Flux / Lux dependency.

---

## References

- Kundur, P. (1994). *Power System Stability and Control*. McGraw-Hill.
- Anderson, P.M. & Fouad, A.A. (2003). *Power System Control and Stability*.
- IEEE Std 1110-2002: *IEEE Guide for Synchronous Generator Modelling*.
- IEEE Std 421.5-2016: *Recommended Practice for Excitation System Models*.
- Pérez-Díaz, J.I. et al. (2014). Participation of Hydro Power Plants in
  Frequency Regulation. *Energies*, 7(1), 88–113.
- IEC 60193:2019. *Hydraulic turbines, storage pumps and pump-turbines —
  Model acceptance tests*.

---

## License

MIT License — see `LICENSE` file.
