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
const N = 500
const P_CALL = 0.6
const BASE_SEED = 60_000_000

const PATTERNS = [
  ("prob_cr_p0.6", nothing, 0),
  ("cr_p0.6_mm1", 1, 1_000),
  ("cr_p0.6_mm3", 3, 2_000),
]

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

function mapslices_mean(mat)
  return mapslices(mean, mat; dims = 1)
end

sys = benchmarks[:F1]
_sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
x0 = fill(1000.0, size(_sys.A, 1))
K_oracle = K -> K_certain(K)
x_oracle, _ = simulate(_sys, H, x0, K_oracle, Kmat)
x1_ideal = [state[1] for state in x_oracle]
tvec = collect(0.0:hd:(H * hd))

function run_pattern(name::String, max_miss::Union{Int, Nothing}, seed_offset::Int)
  trajectories = zeros(N, H + 1)
  rmse_vals = zeros(N)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    pattern = gen_cr_pattern(P_CALL, max_miss, H, MersenneTwister(seed + 1_000))
    x_traj, _, _ = NoisyReach.simulate_with_pattern(_sys, H, x0, pattern_K_wrapper, pattern, Kmat)
    x1_vals = [state[1] for state in x_traj]
    trajectories[trial, :] = x1_vals
    diffs = x1_vals .- x1_ideal
    rmse_vals[trial] = sqrt(mean(diffs .^ 2))
  end
  stats = (
    mean = vec(mapslices_mean(trajectories)),
    min = vec(minimum(trajectories; dims = 1)),
    max = vec(maximum(trajectories; dims = 1)),
  )
  rmse_summary = (mean = mean(rmse_vals), std = std(rmse_vals))
  return stats, rmse_summary
end

pattern_stats = []
for (name, miss, offset) in PATTERNS
  stats, rmse_summary = run_pattern(name, miss, offset)
  push!(pattern_stats, (name = name, stats = stats, rmse_summary = rmse_summary))
  println(@sprintf("%s: mean RMSE=%.4f std RMSE=%.4f", name, rmse_summary.mean, rmse_summary.std))
end

plt = plot(layout = (1, length(pattern_stats)), size = (1500, 400))
for (idx, entry) in enumerate(pattern_stats)
  plot!(plt[idx], tvec, x1_ideal, label = "Ideal x1", color = :forestgreen, linewidth = 2)
  plot!(plt[idx], tvec, entry.stats.mean, label = "Mean x1", color = :blue, linewidth = 2)
  plot!(plt[idx], tvec, entry.stats.min, label = "Min x1", color = :purple, linewidth = 1, linestyle = :dot)
  plot!(plt[idx], tvec, entry.stats.max, label = "Max x1", color = :red, linewidth = 1, linestyle = :dash)
  plot!(plt[idx], xlabel = "Time (s)", ylabel = "x₁", title = entry.name, legend = :topright)
  xlims!(plt[idx], (0, 1.5))
end

out_png = joinpath(@__DIR__, "x1_prob_vs_constrained.png")
savefig(plt, out_png)
println("Wrote $out_png")
