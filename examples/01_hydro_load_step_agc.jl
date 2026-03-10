"""
Example 1 — Hydro AGC-SMIB: load step response with swappable η models.

This script runs the 4-state AGC-SMIB hydro benchmark and compares
three efficiency models:
  (a) Polynomial surrogate (default)
  (b) Toy hill-chart bilinear interpolant
  (c) Custom callable (Gaussian, mimicking a BEP-centred hill chart)

A 10% load step is applied at t = 5 s.
"""

using PowerSystemODELibrary
using OrdinaryDiffEq
using Plots

# ──────────────────────────────────────────────
# Shared simulation setup
# ──────────────────────────────────────────────
tspan  = (0.0, 120.0)
saveat = 0.1
p0     = (p_L = 0.90,)
ΔP_L   = 0.10   # load step size

cb = make_load_step_callback(5.0, p -> (p_L = p.p_L + ΔP_L,))

function run_bench(eta_model; label="")
    bp    = AGCSMIBParams(M=10.0, D=2.0, T_w=1.0, R=0.05, K_i=0.5,
                          eta_fn=eta_model)
    bench = AGCSMIBBenchmark(bp)
    eq    = agc_smib_equilibrium(bp, p0.p_L)
    x0    = [eq.ω, eq.q_n, eq.g, eq.ξ]
    sol   = simulate(bench, x0, tspan, p0;
                     solver=Tsit5(), saveat=saveat, callback=cb)
    println("[$label]  retcode = ", sol.retcode)
    return sol
end

# ──────────────────────────────────────────────
# (a) Polynomial surrogate
sol_poly  = run_bench(PolyEtaSurrogate(); label="Polynomial")

# (b) Toy hill chart
sol_chart = run_bench(build_toy_hillchart(); label="HillChart")

# (c) Custom Gaussian callable (η_fn takes (q,ω,g,h,pn) signature via EtaMLSurrogate)
gauss_eta = EtaMLSurrogate((q,ω,g,h) ->
    0.93 * exp(-0.5*((q-0.9)^2/0.04 + (ω-1.0)^2/0.01)))
sol_gauss = run_bench(gauss_eta; label="GaussianSurrogate")

# ──────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────
for (sol, label) in [(sol_poly,"Poly"), (sol_chart,"HillChart"), (sol_gauss,"Gaussian")]
    ω = [u[1] for u in sol.u]
    m = frequency_metrics(sol.t, ω)
    println("$label:  nadir=$(round(m.nadir_val, digits=4)) pu  |  ",
            "ROCOF=$(round(m.rocof_max, digits=4)) pu/s  |  ",
            "T_settle=$(round(m.settling, digits=1)) s")
end

# ──────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────
p1 = plot(title="Frequency (ω_pu)  — Hydro AGC Load Step",
          xlabel="Time [s]", ylabel="ω [pu]", legend=:bottomright)
plot!(p1, sol_poly.t,  [u[1] for u in sol_poly.u],  label="Polynomial η",  lw=2)
plot!(p1, sol_chart.t, [u[1] for u in sol_chart.u], label="HillChart η",   lw=2, ls=:dash)
plot!(p1, sol_gauss.t, [u[1] for u in sol_gauss.u], label="Gaussian η",    lw=2, ls=:dot)
hline!(p1, [1.0]; lc=:black, ls=:dot, label="ω_ref")
vline!(p1, [5.0]; lc=:red,   ls=:dash, alpha=0.4, label="Load step")

p2 = plot(title="Gate opening (g)",
          xlabel="Time [s]", ylabel="g [pu]", legend=:topleft)
plot!(p2, sol_poly.t,  [u[3] for u in sol_poly.u],  label="Polynomial η", lw=2)
plot!(p2, sol_chart.t, [u[3] for u in sol_chart.u], label="HillChart η",  lw=2, ls=:dash)
plot!(p2, sol_gauss.t, [u[3] for u in sol_gauss.u], label="Gaussian η",   lw=2, ls=:dot)
vline!(p2, [5.0]; lc=:red, ls=:dash, alpha=0.4, label="Load step")

plt = plot(p1, p2; layout=(2,1), size=(900, 600))
display(plt)
savefig(plt, joinpath(@__DIR__, "output_01_hydro_agc.png"))
println("Saved → examples/output_01_hydro_agc.png")
