"""
Example 4 — Induction motor voltage recovery after a voltage dip.

Scenario:
  t = 0.00 s : steady state at V_t = 1.0 pu
  t = 0.50 s : voltage sag to V_t = 0.80 pu  (deep sag — motor decelerates)
  t = 1.50 s : voltage restored to 1.0 pu
  t = 5.00 s : end of simulation

Two motor loads are compared:
  (a) Fan load      (T_L ∝ ω²)  — recovers well
  (b) Constant load (T_L = T_L0) — harder to recover, may stall
"""

using PowerSystemODELibrary
using OrdinaryDiffEq
using Plots

# ──────────────────────────────────────────────
# Motor parameters
# ──────────────────────────────────────────────
base_params = (H_m=0.5, X=3.5, X′=0.17, T′0=0.10, R_r=0.012, T_L0=0.8)

im_fan  = InductionMotorLoad(InductionMotorParams(; base_params..., load_type=:fan))
im_const = InductionMotorLoad(InductionMotorParams(; base_params..., load_type=:constant))

x0_fan   = initialize(im_fan,   (V_t=1.0,))
x0_const = initialize(im_const, (V_t=1.0,))

# ──────────────────────────────────────────────
# Voltage disturbance callbacks
# ──────────────────────────────────────────────
cb_sag     = make_load_step_callback(0.5, _ -> (V_t=0.80,))
cb_restore = make_load_step_callback(1.5, _ -> (V_t=1.00,))
cb = CallbackSet(cb_sag, cb_restore)

# ──────────────────────────────────────────────
# Simulate
# ──────────────────────────────────────────────
function im_ode!(im)
    return (dx, x, p, t) -> dynamics!(dx, x, (V_t=p.V_t,), t, im)
end

sol_fan   = simulate(im_ode!(im_fan),   x0_fan,   (0.0, 5.0), (V_t=1.0,);
                     solver=Rodas4(), saveat=0.01, callback=cb)
sol_const = simulate(im_ode!(im_const), x0_const, (0.0, 5.0), (V_t=1.0,);
                     solver=Rodas4(), saveat=0.01, callback=cb)

# ──────────────────────────────────────────────
# Post-processing
# ──────────────────────────────────────────────
for (sol, label) in [(sol_fan,"Fan"), (sol_const,"Constant torque")]
    println("$label: retcode=$(sol.retcode)")
    slips = [u[3] for u in sol.u]
    ω_min = minimum(1.0 .- slips)
    stalled = any(s -> s > 0.5, slips)
    println("  Min motor speed: $(round(ω_min, digits=3)) pu   stalled=$stalled")
end

# ──────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────
t_fan  = sol_fan.t
t_const = sol_const.t

ωm_fan   = [1.0 - u[3] for u in sol_fan.u]
ωm_const = [1.0 - u[3] for u in sol_const.u]
T_fan    = [load_torque(im_fan.params,   u[3]) for u in sol_fan.u]
T_const  = [load_torque(im_const.params, u[3]) for u in sol_const.u]

# Electrical power
function el_power(sol, im)
    mp = im.params
    [begin
        E′_d=u[1]; E′_q=u[2]
        # assume V_t=1 for simplicity in post-processing
        I_d = (0.0 - E′_d)/mp.X′
        I_q = (1.0 - E′_q)/mp.X′
        (0.0*I_d + 1.0*I_q)   # P = Vd*Id + Vq*Iq, Vd=0
    end for u in sol.u]
end

P_fan   = el_power(sol_fan,   im_fan)
P_const = el_power(sol_const, im_const)

p1 = plot(title="Motor Speed ω_m", xlabel="Time [s]", ylabel="ω_m [pu]",
          legend=:bottomright)
plot!(p1, t_fan,   ωm_fan,   label="Fan load",      lw=2)
plot!(p1, t_const, ωm_const, label="Constant load", lw=2, ls=:dash)
hline!(p1, [1.0]; lc=:black, ls=:dot, label="Sync speed")
vline!(p1, [0.5, 1.5]; lc=:red, ls=:dash, alpha=0.4, label="V sag / restore")

p2 = plot(title="Mechanical Load Torque T_L", xlabel="Time [s]", ylabel="T_L [pu]",
          legend=:bottomright)
plot!(p2, t_fan,   T_fan,   label="Fan load",      lw=2)
plot!(p2, t_const, T_const, label="Constant load", lw=2, ls=:dash)

p3 = plot(title="Electrical Power P", xlabel="Time [s]", ylabel="P [pu]",
          legend=:bottomright)
plot!(p3, t_fan,   P_fan,   label="Fan load",      lw=2)
plot!(p3, t_const, P_const, label="Constant load", lw=2, ls=:dash)
vline!(p3, [0.5, 1.5]; lc=:red, ls=:dash, alpha=0.4, label="")

plt = plot(p1, p2, p3; layout=(3,1), size=(900,900))
display(plt)
savefig(plt, joinpath(@__DIR__, "output_04_induction_motor.png"))
println("Saved → examples/output_04_induction_motor.png")
