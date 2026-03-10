"""
Example 5 — Battery Fast Frequency Response (FFR) after a generation trip.

Scenario:
  Single-area frequency model.  At t = 2 s, a 10% generation loss
  (modelled as ΔP_L = +0.10 pu increase).

Compare:
  (a) No BESS                      — frequency nadir determined by inertia + governor
  (b) BESS K_f=20, P_max=0.10 pu  — modest support
  (c) BESS K_f=40, P_max=0.20 pu  — strong FFR
  (d) BESS with SoC depletion      — derated response

Additionally, a parameter sweep over K_f ∈ {5, 10, 20, 40} shows nadir vs. gain.
"""

using PowerSystemODELibrary
using OrdinaryDiffEq
using Plots

# ──────────────────────────────────────────────
# Single-area base system
# ──────────────────────────────────────────────
sa_params = SingleAreaParams(M=10.0, D=1.5, R=0.05, T_g=0.2, T_ch=0.5)
tspan  = (0.0, 60.0)
saveat = 0.05
t_trip = 2.0
ΔP_gen = 0.10

# ──────────────────────────────────────────────
# ODE: single-area + optional BESS
# ──────────────────────────────────────────────
function make_ode(sa::SingleAreaFrequencyModel,
                  bess::Union{BatteryFFR, Nothing})
    n_sa = n_states(sa)
    n_b  = isnothing(bess) ? 0 : n_states(bess)

    function ode!(dx, x, p, t)
        x_sa   = @view x[1:n_sa]
        dx_sa  = @view dx[1:n_sa]
        Δω     = x_sa[1]
        ω_grid = 1.0 + Δω

        P_bess = 0.0
        if !isnothing(bess)
            x_b  = @view x[n_sa+1:n_sa+n_b]
            dx_b = @view dx[n_sa+1:n_sa+n_b]
            dynamics!(dx_b, x_b, (ω_grid=ω_grid,), t, bess)
            P_bess = x_b[2]   # P_bess state
        end

        dynamics!(dx_sa, x_sa, (ΔP_L = p.ΔP_L - P_bess,), t, sa)
    end
    return ode!, n_sa + n_b
end

sa = SingleAreaFrequencyModel(sa_params)

function run_case(bess_or_nothing; label="")
    ode!, _ = make_ode(sa, bess_or_nothing)
    x0_sa = initialize(sa, ())
    x0_b  = isnothing(bess_or_nothing) ? Float64[] :
            initialize(bess_or_nothing, ())
    x0    = vcat(x0_sa, x0_b)
    p0    = (ΔP_L = 0.0,)
    cb    = make_load_step_callback(t_trip, _ -> (ΔP_L = ΔP_gen,))
    sol   = simulate(ode!, x0, tspan, p0; solver=Tsit5(), saveat, callback=cb)
    ω     = [1.0 + u[1] for u in sol.u]
    m     = frequency_metrics(sol.t, ω)
    println("$label: nadir=$(round(m.nadir_val,digits=5)) pu  ",
            "ROCOF=$(round(m.rocof_max, digits=4)) pu/s  ",
            "T_settle=$(round(m.settling,digits=1)) s")
    return sol, m
end

sol_none,  m_none  = run_case(nothing;                                   label="No BESS       ")
sol_mod,   m_mod   = run_case(BatteryFFR(BatteryFFRParams(K_f=20.0, P_max=0.10)); label="BESS modest   ")
sol_strong,m_strong= run_case(BatteryFFR(BatteryFFRParams(K_f=40.0, P_max=0.20)); label="BESS strong   ")
sol_derat, m_derat = run_case(BatteryFFR(BatteryFFRParams(K_f=40.0, P_max=0.20,
                                         SoC=0.25, SoC_min=0.2));       label="BESS low SoC  ")

# ──────────────────────────────────────────────
# Nadir vs. K_f sweep
# ──────────────────────────────────────────────
Kf_vals = [5.0, 10.0, 20.0, 30.0, 40.0, 60.0]
nadirs  = Float64[]
for Kf in Kf_vals
    bess = BatteryFFR(BatteryFFRParams(K_f=Kf, P_max=0.20, SoC=0.9))
    _, m = run_case(bess; label="K_f=$Kf")
    push!(nadirs, m.nadir_val)
end

# ──────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────
p1 = plot(title="Frequency Response — Battery FFR",
          xlabel="Time [s]", ylabel="ω [pu]", legend=:bottomright)
for (sol, lbl) in [(sol_none,"No BESS"), (sol_mod,"K_f=20, P_max=0.10"),
                   (sol_strong,"K_f=40, P_max=0.20"), (sol_derat,"K_f=40, low SoC")]
    plot!(p1, sol.t, [1.0+u[1] for u in sol.u], label=lbl, lw=2)
end
hline!(p1, [1.0]; lc=:black, ls=:dot, label="ω_ref")
vline!(p1, [t_trip]; lc=:red, ls=:dash, alpha=0.4, label="Gen trip")

p2 = plot(title="Nadir vs. BESS Droop Gain K_f  (P_max=0.20 pu)",
          xlabel="K_f [pu]", ylabel="Frequency nadir [pu]",
          legend=false, marker=:circle, lw=2)
plot!(p2, Kf_vals, nadirs; lw=2, marker=:circle, mc=:blue)
hline!(p2, [minimum(nadirs)]; lc=:red, ls=:dot, alpha=0.6)

plt = plot(p1, p2; layout=(2,1), size=(900,700))
display(plt)
savefig(plt, joinpath(@__DIR__, "output_05_battery_ffr.png"))
println("Saved → examples/output_05_battery_ffr.png")
