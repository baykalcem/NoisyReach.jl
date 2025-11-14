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
const BASE_SEED = 40_000_000
const PROBABILITIES = [0.5, 0.6, 0.7]
const PROB_NAMES = ["prob_cr_p0.5", "prob_cr_p0.6", "prob_cr_p0.7"]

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

function run_probability_mode(name::String, probability::Float64, seed_offset::Int)
  diffs = zeros(N, H + 1)
  call_counts = zeros(N)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    pattern = gen_cr_pattern(probability, nothing, H, MersenneTwister(seed + 1_000))
    x_traj, _, calls = NoisyReach.simulate_with_pattern(_sys, H, x0, pattern_K_wrapper, pattern, Kmat)
    diffs[trial, :] = [state[1] for state in x_traj] .- x1_ideal
    call_counts[trial] = sum(Int.(calls))
  end
  stats = compute_stats(diffs)
  per_trial_rmse = sqrt.(mean(diffs .^ 2; dims = 2))
  summary = (
    mean = mean(per_trial_rmse),
    std = std(per_trial_rmse),
    min = minimum(per_trial_rmse),
    max = maximum(per_trial_rmse),
  )
  call_summary = (mean_calls = mean(call_counts), std_calls = std(call_counts))
  return stats, summary, call_summary
end

plot_entries = []
summary_rows = []
for (idx, (name, p)) in enumerate(zip(PROB_NAMES, PROBABILITIES))
  stats, rmse_summary, call_summary = run_probability_mode(name, p, idx * 1_000)
  push!(plot_entries, (name = name, stats = stats))
  push!(summary_rows, (name = name, probability = p, rmse_summary = rmse_summary))
  println(@sprintf("%s (p=%.0f%%): mean RMSE=%.4f std=%.4f min=%.4f max=%.4f", name, 100 * p,
    rmse_summary.mean, rmse_summary.std, rmse_summary.min, rmse_summary.max))
  println(@sprintf("  calls=%.1f±%.1f (%.1f%% coverage)", call_summary.mean_calls,
    call_summary.std_calls, 100 * call_summary.mean_calls / H))
end

plt = plot(layout = (1, length(plot_entries)), size = (1500, 500))
for (idx, entry) in enumerate(plot_entries)
  plot!(plt[idx], tvec, x1_ideal, label = "Ideal x1", color = :forestgreen, linewidth = 2)
  plot!(plt[idx], tvec, entry.stats.median, label = "Median RMSE", color = :blue, linewidth = 2)
  plot!(plt[idx], tvec, entry.stats.min, label = "Min RMSE", color = :purple, linewidth = 2, linestyle = :dash)
  plot!(plt[idx], tvec, entry.stats.max, label = "Max RMSE", color = :red, linewidth = 2, linestyle = :dot)
  plot!(plt[idx], xlabel = "Time (s)", ylabel = "RMSE of x₁", title = entry.name, legend = :topright)
  xlims!(plt[idx], (0, 1.5))
end

out_png = joinpath(@__DIR__, "probabilistic_pattern_rmse.png")
savefig(plt, out_png)
println("Wrote $out_png")

summary_file = joinpath(@__DIR__, "probabilistic_pattern_rmse_summary.csv")
open(summary_file, "w") do io
  println(io, "mode,probability,mean_rmse,std_rmse,min_rmse,max_rmse")
  for row in summary_rows
    println(io, @sprintf("%s,%.2f,%.6f,%.6f,%.6f,%.6f", row.name, 100 * row.probability,
      row.rmse_summary.mean, row.rmse_summary.std, row.rmse_summary.min, row.rmse_summary.max))
  end
end
println("Wrote $summary_file")
