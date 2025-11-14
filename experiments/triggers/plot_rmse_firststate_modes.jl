#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))
try
  Pkg.instantiate()
catch
end

push!(LOAD_PATH, joinpath(@__DIR__, "..", "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra, Printf
try
  import Plots
catch
  Pkg.add("Plots")
  import Plots
end
using Plots

const SIGMA_EDGE = 0.70
const SIGMA_CLOUD = 0.30
const Dc_e = 0.005
const Dc_c = 0.015
const hd = 0.02
const H = Int(round(1.5 / hd))
const N = 100
const P_CALL = 0.6
const BASE_SEED = 40_000_000

function gen_cr_pattern(p::Float64, max_miss::Union{Int, Nothing}, H::Int, rng::AbstractRNG)
  patt = Bool[]
  miss_count = 0
  for _ in 1:H
    if max_miss !== nothing && miss_count >= max_miss
      push!(patt, true)
      miss_count = 0
    else
      hit = rand(rng) < p
      push!(patt, hit)
      miss_count = hit ? 0 : miss_count + 1
    end
  end
  return patt
end

function pattern_K_wrapper(Km, call_flag)
  return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
end

function compute_stats(diffs::Matrix{Float64})
  rmse = sqrt.(mean(diffs .^ 2; dims = 1))
  abs_vals = abs.(diffs)
  min_vals = vec(minimum(abs_vals; dims = 1))
  max_vals = vec(maximum(abs_vals; dims = 1))
  median_vals = vec(mapslices(median, abs_vals; dims = 1))
  return (mean = vec(rmse), median = median_vals, min = min_vals, max = max_vals)
end

sys = benchmarks[:F1]
_sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
x0 = fill(1000.0, size(_sys.A, 1))
K_oracle = K -> K_certain(K)
x_oracle, _ = simulate(_sys, H, x0, K_oracle, Kmat)
x1_ideal = [state[1] for state in x_oracle]
tvec = collect(0.0:hd:(H * hd))

function run_mode(name::String, max_miss::Union{Int, Nothing}, seed_offset::Int)
  diffs = zeros(N, H + 1)
  call_counts = zeros(N)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    pattern = gen_cr_pattern(P_CALL, max_miss, H, MersenneTwister(seed + 1_000))
    x_traj, _, calls = NoisyReach.simulate_with_pattern(_sys, H, x0, pattern_K_wrapper, pattern, Kmat)
    diffs[trial, :] = [state[1] for state in x_traj] .- x1_ideal
    call_counts[trial] = sum(Int.(calls))
  end
  stats = compute_stats(diffs)
  return stats, mean(call_counts), std(call_counts)
end

modes = [
  ("cr_p0.6_mm1", 1),
  ("cr_p0.6_mm3", 3),
  ("prob_cr_p0.6", nothing)
]

plot_stats = []
for (idx, (name, miss)) in enumerate(modes)
  stats, mean_calls, std_calls = run_mode(name, miss, idx * 1_000)
  push!(plot_stats, (name = name, stats = stats, mean_calls = mean_calls, std_calls = std_calls))
  println(@sprintf("%s: calls=%.1f±%.1f (%.1f%%)", name, mean_calls, std_calls, 100 * mean_calls / H))
end

function run_hybrid()
  diffs = zeros(N, H + 1)
  for trial in 1:N
    seed = BASE_SEED + 10_000 + trial
    Random.seed!(seed)
    x_traj, _ = simulate(_sys, H, x0, (K) -> K_uncertain(K, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0), Kmat)
    diffs[trial, :] = [state[1] for state in x_traj] .- x1_ideal
  end
  stats = compute_stats(diffs)
  push!(plot_stats, (name = "hybrid", stats = stats, mean_calls = H, std_calls = 0.0))
  println(@sprintf("hybrid: calls=%.1f±%.1f (%.1f%%)", H, 0.0, 100.0))
end

run_hybrid()

plt = plot(layout = (2, 2), size = (1400, 800))
for (idx, entry) in enumerate(plot_stats)
  plot!(plt[idx], tvec, x1_ideal, label = "Ideal x1", color = :forestgreen, linewidth = 2)
  plot!(plt[idx], tvec, entry.stats.median, label = "Median RMSE", color = :blue, linewidth = 2)
  plot!(plt[idx], tvec, entry.stats.min, label = "Min RMSE", color = :purple, linewidth = 2, linestyle = :dash)
  plot!(plt[idx], tvec, entry.stats.max, label = "Max RMSE", color = :red, linewidth = 2, linestyle = :dot)
  plot!(plt[idx], xlabel = "Time (s)", ylabel = "RMSE of x1", title = entry.name, legend = :topright)
  xlims!(plt[idx], (0, 1.5))
end

out_png = joinpath(@__DIR__, "rmse_firststate_modes_rmse.png")
savefig(plt, out_png)
println("Wrote $out_png")

out_csv = joinpath(@__DIR__, "rmse_firststate_modes_rmse.csv")
open(out_csv, "w") do io
  println(io, "mode,time,mean_rmse,median_rmse,min_rmse,max_rmse")
  for entry in plot_stats
    for (step, time) in enumerate(tvec)
      println(io, "$(entry.name),$time,$(entry.stats.mean[step]),$(entry.stats.median[step]),$(entry.stats.min[step]),$(entry.stats.max[step])")
    end
  end
end
println("Wrote $out_csv")
