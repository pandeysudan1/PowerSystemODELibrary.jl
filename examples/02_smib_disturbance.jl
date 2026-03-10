"""
Example 2 — SMIB disturbance: fault application and clearing.

A three-phase fault is simulated by setting X_d' very large (near zero
power transfer) from t=0.1 s to t=0.2 s (100 ms fault).  After clearing,
the machine either re-synchronises (stable) or loses synchronism (unstable).

The example sweeps over fault clearing time to illustrate the critical
clearing time (CCT) concept.
"""

using PowerSystemODELibrary
using OrdinaryDiffEq
using Plots

# ──────────────────────────────────────────────
# Machine and network parameters
# ──────────────────────────────────────────────
sw_params   = SwingParams(H=6.0, D=1.5, ω_base=2π*50)
smib_params = SMIBParams(E′=1.05, V_∞=1.00, X_d′=0.30, δ_∞=0.0)
sw          = SwingEquationSMIB(sw_params, smib_params)

# Initial equilibrium for p_m = 0.9 pu
p_m0 = 0.9
δ_eq = equilibrium_angle(sw, p_m0)
x0   = initialize(sw, (δ=δ_eq, ω=1.0))
println("Equilibrium angle: $(round(rad2deg(δ_eq), digits=2))°")

# ──────────────────────────────────────────────
# ODE: swing equation using SMIB power formula
# ──────────────────────────────────────────────
function smib_ode!(dx, x, p, _t)
    # p is a NamedTuple with :X_d′_eff (effective reactance during fault)
    local_sw = SwingEquationSMIB(sw_params, SMIBParams(; smib_params..., X_d′=p.X_d′_eff))
    p_e = smib_electric_power(local_sw, x[1])
    dynamics!(dx, x, (p_m=p_m0, p_e=p_e), 0.0, sw)
end

# ──────────────────────────────────────────────
# Sweep fault clearing time
# ──────────────────────────────────────────────
t_fault_on   = 0.1   # s
clearing_times = [0.10, 0.15, 0.20, 0.25, 0.30]  # s

results = Dict{Float64, Any}()
for t_clear in clearing_times
    # Pre-fault: normal X_d′
    p_normal = (X_d′_eff=smib_params.X_d′,)
    # During fault: X_d′ → very large ≈ zero transfer
    p_fault  = (X_d′_eff=100.0,)

    cb_on  = PresetTimeCallback([t_fault_on], integ -> (integ.p = p_fault))
    cb_off = PresetTimeCallback([t_clear],    integ -> (integ.p = p_normal))
    cb     = CallbackSet(cb_on, cb_off)

    sol = simulate(smib_ode!, x0, (0.0, 5.0), p_normal;
                   solver=Rodas4(), saveat=0.01, callback=cb)
    results[t_clear] = sol
    δ_final = sol.u[end][1]
    status  = abs(δ_final) < 2π ? "STABLE" : "UNSTABLE"
    println("t_clear=$(t_clear)s → δ_final=$(round(rad2deg(δ_final),digits=1))° [$status]")
end

# ──────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────
colors = [:blue, :green, :orange, :red, :purple]
p1 = plot(title="SMIB Fault: Rotor Angle δ",
          xlabel="Time [s]", ylabel="δ [deg]", legend=:topleft, size=(900,500))
p2 = plot(title="SMIB Fault: Speed ω",
          xlabel="Time [s]", ylabel="ω [pu]",  legend=:topright, size=(900,500))

for (i, tc) in enumerate(clearing_times)
    sol = results[tc]
    δ_deg = rad2deg.([u[1] for u in sol.u])
    ω_pu  = [u[2] for u in sol.u]
    plot!(p1, sol.t, δ_deg, label="t_clear=$(tc)s", color=colors[i], lw=2)
    plot!(p2, sol.t, ω_pu,  label="t_clear=$(tc)s", color=colors[i], lw=2)
end
hline!(p1, [rad2deg(δ_eq)]; lc=:black, ls=:dot, label="δ_eq")
hline!(p2, [1.0]; lc=:black, ls=:dot, label="ω_ref")
vline!(p1, [t_fault_on]; lc=:gray, ls=:dash, alpha=0.5, label="Fault on")

plt = plot(p1, p2; layout=(2,1), size=(900, 700))
display(plt)
savefig(plt, joinpath(@__DIR__, "output_02_smib.png"))
println("Saved → examples/output_02_smib.png")
