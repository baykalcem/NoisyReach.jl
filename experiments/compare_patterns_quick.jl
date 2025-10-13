#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra, Printf

const SIGMA_EDGE = 0.70
const SIGMA_CLOUD = 0.30
const H = 30
const N = 400

function mean_trajectory_for_pattern(patt; N=200)
  trajs = zeros(N, H+1)
  call_counts = zeros(Int, N)
  for t in 1:N
    seed = 20251000 + t
    rng = MersenneTwister(seed)
    sys = benchmarks[:F1]
    hd = 0.02; Dc_e = 0.005; Dc_c = 0.04; α = 0.5
    _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, α)
    x0 = fill(1000.0, size(_sys.A,1))

    reset_cloud_state!(patt)
    K_wrapper = function(Km, rest...)
      call_flag = isempty(rest) ? true : rest[1]
      return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
    end
    x, u, calls = simulate_with_pattern(_sys, H, x0, K_wrapper, patt, Kmat)
    trajs[t, :] .= [norm(xx) for xx in x]
    call_counts[t] = sum(calls)
  end
  return mean(trajs, dims=1)[:], mean(call_counts), std(call_counts)
end

alt = [((i-1) % 2) == 0 for i in 1:H]
burst = [((i-1) % 4) < 2 for i in 1:H]

println("Running N=", N, " paired trials for alternating_2 and burst_2of4...")
mean_alt, avg_calls_alt, std_calls_alt = mean_trajectory_for_pattern(alt, N=N)
mean_burst, avg_calls_burst, std_calls_burst = mean_trajectory_for_pattern(burst, N=N)

diff = mean_alt - mean_burst
println(@sprintf("Average calls: alternating_2 = %.3f ± %.3f, burst_2of4 = %.3f ± %.3f", avg_calls_alt, std_calls_alt, avg_calls_burst, std_calls_burst))
println(@sprintf("Max abs diff between mean ||x|| trajectories = %.6g", maximum(abs.(diff))))
println(@sprintf("Mean abs diff = %.6g, RMS diff = %.6g", mean(abs.(diff)), sqrt(mean(diff.^2))))

println("Per-timestep diff (alt - burst):")
for k in 1:length(diff)
  println(@sprintf("k=%2d: %.6g", k-1, diff[k]))
end

if maximum(abs.(diff)) < 1e-6
  println("Trajectories are numerically identical (within 1e-6). Likely RNG ordering / identical draws produced same results.")
elseif maximum(abs.(diff)) < 1e-2
  println("Trajectories are extremely close (max diff < 1e-2) — visually they will look the same on plots.")
else
  println("Trajectories differ noticeably — check plots for timing differences.")
end
