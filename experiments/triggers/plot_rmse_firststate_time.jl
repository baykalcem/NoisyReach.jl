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
const H = 1000
const N = 100
const P_CALL = 0.6
const BASE_SEED = 30_000_000
const THETA_CANDIDATES = [100.0, 50.0, 25.0, 10.0, 5.0, 1.0]

function gen_cr_pattern(p::Float64, max_miss::Union{Int, Nothing}, H::Int, rng::AbstractRNG)
  pattern = Bool[]
  miss_count = 0
  for _ in 1:H
    if max_miss !== nothing && miss_count >= max_miss
      push!(pattern, true)
      miss_count = 0
    else
      hit = rand(rng) < p
      push!(pattern, hit)
      miss_count = hit ? 0 : miss_count + 1
    end
  end
  return pattern
end

function compute_per_time_stats(diffs::Matrix{Float64})
  mean_rmse = sqrt.(mean(diffs .^ 2; dims = 1))
  abs_diff = abs.(diffs)
  min_err = minimum(abs_diff; dims = 1)
  max_err = maximum(abs_diff; dims = 1)
  return (mean = vec(mean_rmse), min = vec(min_err), max = vec(max_err))
end

sys = benchmarks[:F1]
_sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
x0 = fill(1000.0, size(_sys.A, 1))
K_oracle = K -> K_certain(K)
x_oracle, _ = simulate(_sys, H, x0, K_oracle, Kmat)
x1_ideal = [state[1] for state in x_oracle]
tvec = collect(0.0:hd:(H * hd))

function pattern_K_wrapper(Km, call_flag)
  return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
end

function run_pattern(max_miss::Union{Int, Nothing}, seed_offset::Int)
  diffs = zeros(N, H + 1)
  call_counts = Vector{Float64}(undef, N)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    pattern = gen_cr_pattern(P_CALL, max_miss, H, MersenneTwister(seed + 1_000))
    x_traj, _, calls = simulate_with_pattern(_sys, H, x0, pattern_K_wrapper, pattern, Kmat)
    diffs[trial, :] = [state[1] for state in x_traj] .- x1_ideal
    call_counts[trial] = sum(Int.(calls))
  end
  stats = compute_per_time_stats(diffs)
  return stats, (mean_calls = mean(call_counts), std_calls = std(call_counts))
end

function run_trigger(theta::Float64, seed_offset::Int)
  diffs = zeros(N, H + 1)
  call_counts = Vector{Float64}(undef, N)
  trigger_fn = (x, Km) -> NoisyReach.should_call_cloud_controldiff(x, Km, theta; compare = :scalar, σ_edge = SIGMA_EDGE, μ_edge = 0.0)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    x_traj, _, calls = NoisyReach.simulate_with_trigger(_sys, H, x0, pattern_K_wrapper, trigger_fn, Kmat)
    diffs[trial, :] = [state[1] for state in x_traj] .- x1_ideal
    call_counts[trial] = sum(Int.(calls))
  end
  stats = compute_per_time_stats(diffs)
  return stats, (mean_calls = mean(call_counts), std_calls = std(call_counts))
end

println("Collecting RMSE time series for the requested modes (N=$N, H=$H, h=$(hd)).")
cr_mm1_stats, cr_mm1_calls = run_pattern(1, 0)
cr_p60_stats, cr_p60_calls = run_pattern(nothing, 2_000)
trigger_results = Dict{Float64, Tuple{NamedTuple, NamedTuple}}()
for (idx, theta) in enumerate(THETA_CANDIDATES)
  stats, calls = run_trigger(theta, 5_000 + idx * 1_000)
  trigger_results[theta] = (stats, calls)
  println(@sprintf("θ=%.0f -> final mean RMSE=%.3f, calls=%.1f±%.1f", theta, stats.mean[end], calls.mean_calls, calls.std_calls))
end

theta_best, best_mean = let
  best_theta = THETA_CANDIDATES[1]
  best_val = trigger_results[best_theta][1].mean[end]
  for theta in THETA_CANDIDATES
    candidate = trigger_results[theta][1].mean[end]
    if candidate < best_val
      best_theta = theta
      best_val = candidate
    end
  end
  (best_theta, best_val)
end
best_stats, best_calls = trigger_results[theta_best]
trigger_theta100_stats, trigger_theta100_calls = trigger_results[100.0]
println(@sprintf("Selected trigger θ=%.0f with final mean RMSE=%.3f (θ=100 final mean=%.3f)", theta_best, best_stats.mean[end], trigger_theta100_stats.mean[end]))

function theta_label(theta::Float64)
  return theta == floor(theta) ? string(Int(theta)) : @sprintf("%.1f", theta)
end

mode_series = [
  (title = "CR p=0.6, mm1", stats = cr_mm1_stats, calls = cr_mm1_calls),
  (title = "Random p=0.6", stats = cr_p60_stats, calls = cr_p60_calls),
  (title = "Trigger θ=100", stats = trigger_theta100_stats, calls = trigger_theta100_calls),
  (title = "Trigger θ=$(theta_label(theta_best))", stats = best_stats, calls = best_calls)
]

for entry in mode_series
  final_mean = entry.stats.mean[end]
  final_max = entry.stats.max[end]
  final_min = entry.stats.min[end]
  call_pct = 100 * entry.calls.mean_calls / H
  println(@sprintf("%s final mean=%.3f max=%.3f min=%.3f, calls=%.1f±%.1f (%.1f%%)", entry.title, final_mean, final_max, final_min, entry.calls.mean_calls, entry.calls.std_calls, call_pct))
end

plt = plot(layout = (2, 2), size = (1100, 900))
for (idx, entry) in enumerate(mode_series)
  plot!(plt[idx], tvec, entry.stats.mean, label = "Mean RMSE", color = :blue, linewidth = 2)
  plot!(plt[idx], tvec, entry.stats.max, label = "Max RMSE", color = :red, linewidth = 2, linestyle = :dash)
  plot!(plt[idx], tvec, entry.stats.min, label = "Min RMSE", color = :purple, linewidth = 2, linestyle = :dot)
  plot!(plt[idx], tvec, zeros(length(tvec)), label = "Ideal (zero error)", color = :black, linewidth = 1, linestyle = :dashdot)
  plot!(plt[idx], xlabel = "Time (s)", ylabel = "RMSE of x₁", title = entry.title, legend = :topright)
end

out_png = joinpath(@__DIR__, "rmse_firststate_modes.png")
savefig(plt, out_png)
println("Wrote $out_png")

out_csv = joinpath(@__DIR__, "rmse_firststate_timeseries.csv")
open(out_csv, "w") do io
  println(io, "mode,time,mean_rmse,min_rmse,max_rmse")
  for entry in mode_series
    for (idx, time) in enumerate(tvec)
      println(io, "$(entry.title),$time,$(entry.stats.mean[idx]),$(entry.stats.min[idx]),$(entry.stats.max[idx])")
    end
  end
end
println("Wrote $out_csv")
