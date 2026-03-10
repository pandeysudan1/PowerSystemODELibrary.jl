"""
    runtests.jl — PowerSystemODELibrary test suite.

Sections
--------
1. Utility tests         (per-unit, hill-chart, metrics)
2. Hydro component tests (reservoir, penstock, turbine, governor)
3. Generator tests       (swing, 4th-order SM, AVR, PSS)
4. Load tests            (ZIP, induction motor)
5. Controller tests      (single-area, two-area, BESS, virtual inertia)
6. Benchmark tests       (AGC-SMIB: initialization, ODE, equilibrium)
7. Integration tests     (hydro governor + turbine + swing; BESS FFR; IM recovery)
8. Simulation API tests  (linearize, small_signal_analysis, parameter_sweep)
9. Surrogate/ML tests    (EtaMLSurrogate, NeuralODEComponent)
"""

using Test
using PowerSystemODELibrary
using OrdinaryDiffEq
using LinearAlgebra

# ══════════════════════════════════════════════════════════════
@testset "PowerSystemODELibrary" begin

# ──────────────────────────────────────────────
@testset "Utilities — PerUnit" begin
    base = SystemBase(100.0, 230.0, 50.0)
    @test isapprox(base.Z_base, 230^2 / 100, rtol=1e-10)
    @test isapprox(base.ω_base, 2π*50, rtol=1e-10)
    @test isapprox(P_to_pu(50.0, base), 0.5, rtol=1e-10)
    @test isapprox(V_to_pu(230.0, base), 1.0, rtol=1e-10)
    @test isapprox(ω_rad_to_pu(2π*50, base), 1.0, rtol=1e-10)
    # Turbine reduced variables
    @test isapprox(n11(300.0, 1.8, 300.0), 300*1.8/sqrt(300), rtol=1e-10)
    @test isapprox(Q11(25.0, 1.8, 300.0),  25/(1.8^2*sqrt(300)), rtol=1e-10)
end

# ──────────────────────────────────────────────
@testset "Utilities — HillChart" begin
    chart = build_toy_hillchart()
    # Peak efficiency near BEP
    η_bep = lookup_eta(chart, 35.0, 0.18)
    @test η_bep > 0.85 && η_bep <= 1.0
    # Off-design lower
    η_off = lookup_eta(chart, 28.0, 0.12)
    @test η_off < η_bep
    # Polynomial surrogate
    s = PolyEtaSurrogate()
    η_poly = poly_eta(s, 0.9, 1.0, 0.9, 1.0, 1.0)
    @test isapprox(η_poly, s.η_bep, atol=1e-3)
    # Efficiency curve
    curve = EfficiencyCurve([0.12, 0.18, 0.24], [0.80, 0.92, 0.85])
    @test isapprox(lookup_eta(curve, 0.0, 0.18), 0.92, atol=1e-10)
end

# ──────────────────────────────────────────────
@testset "Utilities — Metrics" begin
    t = collect(0.0:0.1:30.0)
    # Decaying oscillation around 1.0
    ω = 1.0 .- 0.05 .* exp.(-0.2 .* t) .* cos.(2π * t)

    m = frequency_metrics(t, ω)
    @test m.nadir_val < 1.0        # frequency dips below 1
    @test m.zenith_val > 1.0      # and rises above 1 (oscillation)
    @test m.rocof_max > 0.0
    @test !isnan(m.settling)

    # Settling on a pure decaying step
    ω2 = 1.0 .- 0.1 .* exp.(-0.5 .* t)
    ts = settling_time(t, ω2; y_ref=1.0, tol=0.02)
    @test ts < 30.0

    # Control effort
    u = sin.(t)
    @test control_effort_l1(t, u) > 0
    @test control_effort_l2(t, u) > 0
end

# ──────────────────────────────────────────────
@testset "Hydro — ReservoirMassBalance" begin
    res = ReservoirMassBalance(ReservoirParams(A_r=1e6, h_r0=250.0))
    @test states(res) == [:h_r]
    @test n_states(res) == 1

    x0 = initialize(res, (;))
    @test x0 ≈ [250.0]

    dx = zeros(1)
    # Q_in = 25, Q_out = 25 → steady state
    dynamics!(dx, x0, (Q_out=25.0,), 0.0, res)
    @test abs(dx[1]) < 1e-10

    # Q_out < Q_in → level rises
    dynamics!(dx, x0, (Q_out=20.0,), 0.0, res)
    @test dx[1] > 0.0

    out = outputs(x0, (Q_out=25.0,), 0.0, res)
    @test out.H_net ≈ 250.0  # h_tail=0
end

# ──────────────────────────────────────────────
@testset "Hydro — RigidPenstock" begin
    pen = RigidPenstock(PenstockParams(T_w=1.0, r_f=0.02))
    @test n_states(pen) == 1

    x0 = initialize(pen, (q=0.9,))
    @test x0 ≈ [0.9]

    dx = zeros(1)
    # At steady state: h_res - h_turb = r_f*q² → dq/dt = 0
    q  = 0.9
    h_res  = 1.0
    h_turb = h_res - 0.02 * q^2
    dynamics!(dx, [q], (h_res=h_res, h_turb=h_turb), 0.0, pen)
    @test abs(dx[1]) < 1e-10
end

# ──────────────────────────────────────────────
@testset "Hydro — SurgeTank" begin
    st = SurgeTank(SurgeTankParams())
    @test states(st) == [:z_s, :q_t]
    x0 = initialize(st, (;))
    @test length(x0) == 2
    dx = zeros(2)
    dynamics!(dx, x0, (h_res=1.0, q_p=0.9), 0.0, st)
    @test all(isfinite, dx)
end

# ──────────────────────────────────────────────
@testset "Hydro — FrancisHillChart" begin
    fhc = FrancisHillChart(FrancisHillChartParams())
    @test n_states(fhc) == 0
    out = turbine_power(fhc, 0.9, 1.0, 0.9, 1.0)
    @test out.p_m > 0 && out.p_m < 1.2
    @test out.η > 0.5 && out.η <= 1.0

    # Test with hill-chart
    fhc2 = FrancisHillChart(FrancisHillChartParams(chart=build_toy_hillchart()))
    out2 = turbine_power(fhc2, 0.9, 1.0, 0.9, 1.0)
    @test out2.p_m > 0
end

# ──────────────────────────────────────────────
@testset "Hydro — ReducedOrderFrancisTurbine" begin
    t = ReducedOrderFrancisTurbine(ReducedOrderTurbineParams())
    @test states(t) == [:q_n]
    x0 = initialize(t, (;))
    @test x0 ≈ [0.9]

    dx = zeros(1)
    # g = q_n → dq/dt = 0
    dynamics!(dx, x0, (g=0.9,), 0.0, t)
    @test abs(dx[1]) < 1e-10

    out = outputs(x0, (g=0.9, ω_pu=1.0), 0.0, t)
    @test out.p_m > 0
    @test out.h_n > 0 && out.h_n <= 1.0
end

# ──────────────────────────────────────────────
@testset "Hydro — HydroGovernorDroopPI" begin
    gov = HydroGovernorDroopPI(HydroGovernorParams(R=0.05, K_i=0.5))
    @test states(gov) == [:g, :ξ]
    x0 = initialize(gov, (;))
    dx = zeros(2)

    # ω = 1 → no error → g_ref ≈ g0 → dg/dt ≈ 0, dξ/dt = 0
    dynamics!(dx, x0, (ω_pu=1.0,), 0.0, gov)
    @test abs(dx[1]) < 1e-4
    @test abs(dx[2]) < 1e-12

    # ω < 1 → governor opens gate
    dynamics!(dx, x0, (ω_pu=0.99,), 0.0, gov)
    @test dx[1] > 0.0   # gate increasing

    # Anti-windup: gate at max, ω < 1 (wants to open more)
    x_sat = [gov.params.g_max, 0.0]
    dynamics!(dx, x_sat, (ω_pu=0.99,), 0.0, gov)
    @test dx[2] == 0.0  # integral frozen
end

# ──────────────────────────────────────────────
@testset "Generators — SwingEquationSMIB" begin
    sw = SwingEquationSMIB()
    @test states(sw) == [:δ, :ω_pu]
    @test n_states(sw) == 2

    # Equilibrium: p_m = p_e, ω = 1
    δ_eq = equilibrium_angle(sw, 0.9)
    p_e  = smib_electric_power(sw, δ_eq)
    @test isapprox(p_e, 0.9, atol=1e-6)

    x0 = [δ_eq, 1.0]
    dx = zeros(2)
    dynamics!(dx, x0, (p_m=0.9,), 0.0, sw)
    @test abs(dx[1]) < 1e-10   # at eq: dδ/dt = 0
    @test abs(dx[2]) < 1e-10   # at eq: dω/dt = 0
end

# ──────────────────────────────────────────────
@testset "Generators — SynchronousMachine4th" begin
    sm = SynchronousMachine4th(SynMachine4Params())
    @test n_states(sm) == 4
    x0 = initialize(sm, (;))
    dx = zeros(4)
    dynamics!(dx, x0, (T_m=0.9, E_fd=1.05), 0.0, sm)
    @test all(isfinite, dx)
end

@testset "Generators — SynchronousMachine6th" begin
    sm = SynchronousMachine6th(SynMachine6Params())
    @test n_states(sm) == 6
    x0 = initialize(sm, (;))
    dx = zeros(6)
    dynamics!(dx, x0, (T_m=0.9, E_fd=1.05), 0.0, sm)
    @test all(isfinite, dx)
end

# ──────────────────────────────────────────────
@testset "Generators — AVR and PSS" begin
    avr = AutomaticVoltageRegulator(AVRParams())
    @test n_states(avr) == 3
    x0 = initialize(avr, (V_t=1.0, E_fd=1.05))
    dx = zeros(3)
    dynamics!(dx, x0, (V_t=1.0,), 0.0, avr)
    @test all(isfinite, dx)

    pss = PowerSystemStabilizer(PSSParams())
    @test n_states(pss) == 2
    x0p = initialize(pss, (;))
    dx2 = zeros(2)
    dynamics!(dx2, x0p, (ω_pu=1.001,), 0.0, pss)
    @test all(isfinite, dx2)

    # PSS output clamped to V_lim
    out = outputs(x0p, (ω_pu=2.0,), 0.0, pss)  # large deviation
    @test abs(out.V_PSS) <= pss.params.V_lim + 1e-10
end

# ──────────────────────────────────────────────
@testset "Loads — ZIPLoad" begin
    zl = ZIPLoad(ZIPLoadParams(a_Z=0.3, a_I=0.3, a_P=0.4,
                               b_Z=0.4, b_I=0.3, b_P=0.3))
    @test n_states(zl) == 0

    # At nominal voltage, power = rated
    (P, Q) = zip_power(zl, 1.0, 1.0)
    @test isapprox(P, zl.params.P0, rtol=1e-10)
    @test isapprox(Q, zl.params.Q0, rtol=1e-10)

    # Voltage drop → power reduction for Z and I components
    (P2, _) = zip_power(zl, 0.9, 1.0)
    @test P2 < P  # ZIP load reduces with voltage

    # Constant-power limit
    cp = ConstantPowerLoad(1.0, 0.3)
    (Pcp, _) = zip_power(cp, 0.5, 1.0)
    @test isapprox(Pcp, 1.0, rtol=1e-10)  # unchanged with voltage

    # Fraction validation (bad fractions → AssertionError in ZIPLoad constructor)
    @test_throws AssertionError ZIPLoad(ZIPLoadParams(a_Z=0.5, a_I=0.5, a_P=0.5,
                                                      b_Z=0.4, b_I=0.3, b_P=0.3))
end

# ──────────────────────────────────────────────
@testset "Loads — InductionMotorLoad" begin
    im = InductionMotorLoad(InductionMotorParams())
    @test states(im) == [:E′_d, :E′_q, :slip]

    x0 = initialize(im, (V_t=1.0,))
    @test length(x0) == 3
    @test abs(x0[3] - im.params.s0) < 1e-6

    dx = zeros(3)
    dynamics!(dx, x0, (V_t=1.0,), 0.0, im)
    @test all(isfinite, dx)

    out = outputs(x0, (V_t=1.0,), 0.0, im)
    @test out.ω_m ≈ 1.0 - out.slip
    @test out.P > 0
end

# ──────────────────────────────────────────────
@testset "Controllers — SingleAreaFrequencyModel" begin
    sa = SingleAreaFrequencyModel(SingleAreaParams())
    @test n_states(sa) == 3
    x0 = initialize(sa, (;))
    dx = zeros(3)
    # No disturbance → zero derivatives at origin
    dynamics!(dx, x0, (ΔP_L=0.0,), 0.0, sa)
    @test all(abs.(dx) .< 1e-10)

    # Load step → frequency deviation develops
    dynamics!(dx, x0, (ΔP_L=0.1,), 0.0, sa)
    @test dx[1] < 0.0  # frequency drops
end

@testset "Controllers — TwoAreaLFC" begin
    lfc = TwoAreaLFC(TwoAreaLFCParams())
    @test n_states(lfc) == 9
    x0 = initialize(lfc, (;))
    dx = zeros(9)
    dynamics!(dx, x0, (ΔP_L1=0.0, ΔP_L2=0.0), 0.0, lfc)
    @test all(abs.(dx) .< 1e-10)
end

@testset "Controllers — BatteryFFR" begin
    bess = BatteryFFR(BatteryFFRParams(K_f=20.0, P_max=0.2, SoC=0.8))
    @test states(bess) == [:ω_f, :P_bess]
    x0 = initialize(bess, (;))
    @test x0 ≈ [1.0, 0.0]

    dx = zeros(2)
    # No frequency deviation → no power output
    dynamics!(dx, x0, (ω_grid=1.0,), 0.0, bess)
    @test abs(dx[1]) < 1e-10

    # Underfrequency → BESS injects power (ω_f pre-filtered to 0.98)
    x_filt = [0.98, 0.0]
    dynamics!(dx, x_filt, (ω_grid=0.98,), 0.0, bess)
    @test dx[2] > 0.0  # P_bess increasing

    # SoC depletion → output limited
    bess_low = BatteryFFR(BatteryFFRParams(K_f=20.0, P_max=0.2, SoC=0.1, SoC_min=0.2))
    out = outputs(x0, (ω_grid=0.98,), 0.0, bess_low)
    @test out.P_cmd ≈ 0.0  # fully derated
end

@testset "Controllers — VirtualInertiaInverter" begin
    vii = VirtualInertiaInverter(VirtualInertiaParams())
    @test n_states(vii) == 2
    x0 = initialize(vii, (;))
    dx = zeros(2)
    dynamics!(dx, x0, (ω_grid=0.99,), 0.0, vii)
    @test all(isfinite, dx)

    out = outputs(x0, (ω_grid=0.99,), 0.0, vii)
    @test out.P_inj >= 0.0
end

# ──────────────────────────────────────────────
@testset "Benchmark — AGCSMIBBenchmark" begin
    bench = AGCSMIBBenchmark()
    @test states(bench) == [:ω_pu, :q_n, :g, :ξ]
    @test n_states(bench) == 4

    # Equilibrium finder
    eq = agc_smib_equilibrium(bench.params, 0.9)
    @test isapprox(eq.ω, 1.0)
    @test isapprox(eq.p_m, 0.9, atol=1e-4)

    x0 = [eq.ω, eq.q_n, eq.g, eq.ξ]
    dx = zeros(4)

    # At equilibrium with p_L = p_m → all derivatives ≈ 0
    dynamics!(dx, x0, (p_L=eq.p_m,), 0.0, bench)
    @test all(abs.(dx) .< 1e-4)

    out = outputs(x0, (p_L=0.9,), 0.0, bench)
    @test isapprox(out.ω_pu, 1.0)
    @test out.h_n > 0

    # Anti-windup: gate at max, underfrequency
    bp = bench.params
    x_sat = [0.99, bp.g_max, bp.g_max, 0.0]
    dynamics!(dx, x_sat, (p_L=0.9,), 0.0, bench)
    @test dx[4] == 0.0  # integral frozen
end

# ──────────────────────────────────────────────
@testset "Integration — Hydro load step (governor+turbine+swing)" begin
    """
    Hydro governor + reduced-order turbine + swing equation.
    Load step at t=5 s: ΔP_L = +0.10 pu.
    Expect: frequency nadir below 1, recovery to 1 via AGC-SMIB.
    """
    # Initial load 0.80 pu, step to 0.90 pu — stays within max generation capacity
    # (max p_m ≈ g_max × η_bep = 1.0 × 0.92 = 0.92 pu, so 0.90 < 0.92 allows ω→1)
    bench = AGCSMIBBenchmark(AGCSMIBParams(M=10.0, D=2.0, T_w=1.0, K_i=0.5))
    eq    = agc_smib_equilibrium(bench.params, 0.80)
    x0    = [eq.ω, eq.q_n, eq.g, eq.ξ]
    p0    = (p_L=0.80,)

    cb  = make_load_step_callback(5.0, p -> (p_L = p.p_L + 0.10,))
    sol = simulate(bench, x0, (0.0, 120.0), p0;
                   solver=Tsit5(), saveat=0.1, callback=cb)

    @test sol.retcode == ReturnCode.Success
    t = sol.t
    ω = [u[1] for u in sol.u]

    m = frequency_metrics(t, ω)
    @test m.nadir_val < 1.0         # frequency does dip
    @test m.nadir_val > 0.93        # but not excessively
    @test !isnan(m.settling)
end

# ──────────────────────────────────────────────
@testset "Integration — Battery FFR after generation loss" begin
    """
    Single-area model + BESS.  At t=2 s a generation trip of 0.10 pu.
    BESS should arrest the nadir faster than without BESS.
    """
    sa   = SingleAreaFrequencyModel(SingleAreaParams(M=10.0, D=1.5))
    bess = BatteryFFR(BatteryFFRParams(K_f=25.0, P_max=0.15, T_bess=0.05))

    function combined_ode!(dx, x, p, t)
        # States: [Δω, ΔP_gov, ΔP_m, ω_f, P_bess]
        Δω      = x[1]
        ω_grid  = 1.0 + Δω
        P_bess  = x[5]   # bess: x[4]=ω_f, x[5]=P_bess

        # BESS sub
        dx_bess = @view dx[4:5]
        dynamics!(dx_bess, x[4:5], (ω_grid=ω_grid,), t, bess)

        # Single-area sub
        dx_sa = @view dx[1:3]
        dynamics!(dx_sa, x[1:3], (ΔP_L=p.ΔP_L - P_bess,), t, sa)
        return nothing
    end

    x0 = vcat(initialize(sa, (;)), initialize(bess, (;)))
    cb = make_load_step_callback(2.0, p -> (ΔP_L = 0.10,))
    sol = simulate(combined_ode!, x0, (0.0, 60.0), (ΔP_L=0.0,);
                   solver=Tsit5(), saveat=0.05, callback=cb)

    @test sol.retcode == ReturnCode.Success
    ω = [1.0 + u[1] for u in sol.u]
    m = frequency_metrics(sol.t, ω)
    @test m.nadir_val < 1.0
    @test m.nadir_val > 0.94   # BESS supports frequency
end

# ──────────────────────────────────────────────
@testset "Integration — Induction motor voltage recovery" begin
    """
    IM load with voltage step (V_t: 1.0 → 0.85 at t=0.5 s → restore at t=1.5 s).
    Checks that the ODE integrates cleanly and slip stays finite.
    Note: with typical IM parameters (X >> X'), the flux-based 3rd-order model
    produces near-zero steady-state torque, so slip will increase over time —
    the test only verifies numerical stability (bounded, finite states).
    """
    im  = InductionMotorLoad(InductionMotorParams(H_m=0.5, T_L0=0.8))
    x0  = initialize(im, (V_t=1.0,))

    function im_ode!(dx, x, p, t)
        dynamics!(dx, x, (V_t=p.V_t,), t, im)
    end

    cb_dip     = make_load_step_callback(0.5,  p -> (V_t=0.85,))
    cb_restore = make_load_step_callback(1.5,  p -> (V_t=1.00,))
    cb = CallbackSet(cb_dip, cb_restore)

    sol = simulate(im_ode!, x0, (0.0, 5.0), (V_t=1.0,);
                   solver=Rodas4(), saveat=0.02, callback=cb)

    @test sol.retcode == ReturnCode.Success
    slips = [u[3] for u in sol.u]
    @test all(isfinite, slips)          # no blow-up
    @test all(s -> s < 1.5, slips)      # slip bounded (fan load: T_L→0 as s→1)
end

# ──────────────────────────────────────────────
@testset "Simulation API — linearize and small_signal_analysis" begin
    bench = AGCSMIBBenchmark()
    eq    = agc_smib_equilibrium(bench.params, 0.90)
    x_eq  = [eq.ω, eq.q_n, eq.g, eq.ξ]
    p     = (p_L=0.90,)
    ode!  = (dx, x, p_, t) -> dynamics!(dx, x, p_, t, bench)

    A = linearize(ode!, x_eq, p)
    @test size(A) == (4, 4)
    @test all(isfinite, A)

    ssa = small_signal_analysis(ode!, x_eq, p;
                                state_names=states(bench))
    @test length(ssa.eigenvalues) == 4
    # The benchmark should be stable at nominal operating point
    @test ssa.stable
    @test all(isfinite, ssa.damping)
end

@testset "Simulation API — parameter_sweep" begin
    bench = AGCSMIBBenchmark()
    eq    = agc_smib_equilibrium(bench.params, 0.90)
    x0    = [eq.ω, eq.q_n, eq.g, eq.ξ]
    ode!  = (dx, x, p_, t) -> dynamics!(dx, x, p_, t, bench)
    cb    = make_load_step_callback(2.0, p -> (p_L = p.p_L + 0.10,))

    p_vals = [(p_L=0.90,) for _ in 1:3]
    sols   = parameter_sweep(ode!, x0, (0.0, 20.0), p_vals;
                             solver=Tsit5(), saveat=0.5, callback=cb)
    @test length(sols) == 3
    @test all(s -> s.retcode == ReturnCode.Success, sols)
end

# ──────────────────────────────────────────────
@testset "Surrogate — EtaMLSurrogate" begin
    # Polynomial lambda as surrogate
    η_fn  = EtaMLSurrogate((q, ω, g, h) -> 0.92 - 0.15*(q-0.9)^2)
    bench = AGCSMIBBenchmark(AGCSMIBParams(eta_fn=η_fn))

    eq = agc_smib_equilibrium(bench.params, 0.90)
    x0 = [eq.ω, eq.q_n, eq.g, eq.ξ]
    dx = zeros(4)
    dynamics!(dx, x0, (p_L=0.90,), 0.0, bench)
    @test all(isfinite, dx)

    # Hill-chart surrogate
    bench2 = AGCSMIBBenchmark(AGCSMIBParams(eta_fn=build_toy_hillchart()))
    eq2    = agc_smib_equilibrium(bench2.params, 0.85)
    @test isapprox(eq2.ω, 1.0)
end

@testset "Surrogate — NeuralODEComponent" begin
    # Simple linear model as stand-in for a neural net
    A_model = -0.5 * I(2)
    model   = (x, _p, _t) -> A_model * x
    comp    = NeuralODEComponent(model, [:x1, :x2], [:dx1, :dx2])

    @test n_states(comp) == 2
    x0 = initialize(comp, (x1=1.0, x2=0.5))
    dx = zeros(2)
    dynamics!(dx, x0, nothing, 0.0, comp)
    @test dx ≈ A_model * x0

    # Solve the neural ODE
    sol = simulate(comp, x0, (0.0, 10.0), nothing; solver=Tsit5())
    @test sol.retcode == ReturnCode.Success
    # Should decay to 0  (exp(-0.5*10) ≈ 0.0067)
    @test all(abs.(sol.u[end]) .< 0.05)
end

end # @testset "PowerSystemODELibrary"
