#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
try Pkg.instantiate() catch end

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, Printf

const SIGMA_EDGE = 0.70
const H = 30
const N = 500

vals = Float64[]

for t in 1:N
  seed = 1_000_000 + t
  Random.seed!(seed)
  sys = benchmarks[:F1]
  hd = 0.02; Dc_e = 0.005; Dc_c = 0.04; α = 0.5
  _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, α)
  x0 = fill(1000.0, size(_sys.A,1))

  # simulate under oracle to get representative states along trajectory
  K_oracle = K -> K_certain(K)
  x_traj = NoisyReach.simulate(_sys, H, x0, K_oracle, Kmat)[1]

  for k in 1:H
    xk = x_traj[k]
    # sample edge's noisy gains (two-row variant)
    K_edge_sampled = K_uncertain(Kmat, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
    u_edge = -K_edge_sampled * xk
    u_cloud_nom = -K_certain(Kmat) * xk
    idx = min(2, length(u_edge))
    push!(vals, abs(u_edge[idx] - u_cloud_nom[idx]))
  end
end

qs = [0.0, 1.0, 5.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0, 100.0]
prct = quantile(vals, qs ./ 100)

println("Computed $(length(vals)) samples of |u_edge[2]-u_cloud_nom[2]| (N=$(N), H=$(H))")
for (q, v) in zip(qs, prct)
  @printf("%5.1f%% quantile: %.6f\n", q, v)
end

mean_v = mean(vals)
std_v = std(vals)
@printf("mean = %.6f, std = %.6f\n", mean_v, std_v)

θ = 100.0
pct_le = 100.0 * sum(v -> v <= θ, vals) / length(vals)
@printf("Fraction of samples <= %.1f: %.3f%%\n", θ, pct_le)

open(joinpath(@__DIR__, "trigger_diff_percentiles.csv"), "w") do io
  println(io, "quantile, value")
  for (q, v) in zip(qs, prct)
    @printf(io, "%.1f,%.6f\n", q, v)
  end
  @printf(io, "mean,%.6f\n", mean_v)
  @printf(io, "std,%.6f\n", std_v)
  @printf(io, "theta=%.1f_percentile_le,%.6f\n", θ, pct_le)
end

println("Wrote experiments/trigger_diff_percentiles.csv")
