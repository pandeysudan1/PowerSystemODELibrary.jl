"""
Example 3 — Two-area LFC / AGC with tie-line power oscillations.

Area 1 has a 5% load step at t=2 s.
We compare:
  (a) No AGC integral (K_I = 0)     — frequency error persists
  (b) With AGC integral (K_I = 0.3) — frequency and ACE restored to zero
"""

using PowerSystemODELibrary
using OrdinaryDiffEq
using Plots

# ──────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────
common = (M1=12.0, M2=10.0, D1=1.5, D2=1.5,
          R1=0.05, R2=0.05,
          T_g1=0.2, T_g2=0.2, T_ch1=0.5, T_ch2=0.5,
          T_12=0.2, B1=21.5, B2=21.5)

tspan  = (0.0, 120.0)
saveat = 0.1
p0     = (ΔP_L1=0.0, ΔP_L2=0.0)
cb     = make_load_step_callback(2.0, _ -> (ΔP_L1=0.05, ΔP_L2=0.0))

# ──────────────────────────────────────────────
# (a) No integral action
# ──────────────────────────────────────────────
lfc_droop = TwoAreaLFC(TwoAreaLFCParams(; common..., K_I1=0.0, K_I2=0.0))
x0_d      = initialize(lfc_droop, ())
sol_droop  = simulate(lfc_droop, x0_d, tspan, p0;
                      solver=Tsit5(), saveat, callback=cb)

# ──────────────────────────────────────────────
# (b) With AGC integral
# ──────────────────────────────────────────────
lfc_agc   = TwoAreaLFC(TwoAreaLFCParams(; common..., K_I1=0.3, K_I2=0.3))
x0_a      = initialize(lfc_agc, ())
sol_agc    = simulate(lfc_agc, x0_a, tspan, p0;
                      solver=Tsit5(), saveat, callback=cb)

# ──────────────────────────────────────────────
# Print steady-state errors
# ──────────────────────────────────────────────
for (sol, label) in [(sol_droop,"Droop only"), (sol_agc,"Droop + AGC")]
    ω1_ss = 1.0 + sol.u[end][1]
    ω2_ss = 1.0 + sol.u[end][4]
    Pt_ss = sol.u[end][7]
    println("$label:  ω1=$(round(ω1_ss,digits=5)) pu,  ",
            "ω2=$(round(ω2_ss,digits=5)) pu,  ΔP_tie=$(round(Pt_ss,digits=5)) pu")
end

# ──────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────
for (sol, lbl) in [(sol_droop,"Droop"), (sol_agc,"AGC")]
    t  = sol.t
    ω1 = 1.0 .+ [u[1] for u in sol.u]
    m  = frequency_metrics(t, ω1; ω_ref=1.0)
    println("$lbl area-1: nadir=$(round(m.nadir_val,digits=5)) pu")
end

# ──────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────
t_d = sol_droop.t;  t_a = sol_agc.t

Δω1_d  = [u[1] for u in sol_droop.u]
Δω1_a  = [u[1] for u in sol_agc.u]
Δω2_d  = [u[4] for u in sol_droop.u]
Δω2_a  = [u[4] for u in sol_agc.u]
Pt_d   = [u[7] for u in sol_droop.u]
Pt_a   = [u[7] for u in sol_agc.u]

p1 = plot(title="Area-1 Frequency Deviation Δω₁",
          xlabel="Time [s]", ylabel="Δω [pu]", legend=:bottomright)
plot!(p1, t_d, Δω1_d, label="Droop only",  lw=2)
plot!(p1, t_a, Δω1_a, label="Droop + AGC", lw=2, ls=:dash)
hline!(p1, [0.0]; lc=:black, ls=:dot, label="Target")
vline!(p1, [2.0]; lc=:red, ls=:dash, alpha=0.4, label="Load step")

p2 = plot(title="Area-2 Frequency Deviation Δω₂",
          xlabel="Time [s]", ylabel="Δω [pu]", legend=:bottomright)
plot!(p2, t_d, Δω2_d, label="Droop only",  lw=2)
plot!(p2, t_a, Δω2_a, label="Droop + AGC", lw=2, ls=:dash)
hline!(p2, [0.0]; lc=:black, ls=:dot, label="Target")

p3 = plot(title="Tie-line Power Deviation ΔP_tie",
          xlabel="Time [s]", ylabel="ΔP_tie [pu]", legend=:topright)
plot!(p3, t_d, Pt_d, label="Droop only",  lw=2)
plot!(p3, t_a, Pt_a, label="Droop + AGC", lw=2, ls=:dash)
hline!(p3, [0.0]; lc=:black, ls=:dot, label="Target")

plt = plot(p1, p2, p3; layout=(3,1), size=(900, 900))
display(plt)
savefig(plt, joinpath(@__DIR__, "output_03_two_area.png"))
println("Saved → examples/output_03_two_area.png")
