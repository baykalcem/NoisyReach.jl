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
const BASE_SEED = 50_000_000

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

sys = benchmarks[:F1]
_sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
x0 = fill(1000.0, size(_sys.A, 1))
K_oracle = K -> K_certain(K)
x_oracle, _ = simulate(_sys, H, x0, K_oracle, Kmat)
x1_ideal = [state[1] for state in x_oracle]
tvec = collect(0.0:hd:(H * hd))

const THETA = 100.0

function run_pattern(name::String, max_miss::Union{Int, Nothing}, seed_offset::Int)
  trajectories = zeros(N, H + 1)
  call_counts = zeros(N)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    pattern = gen_cr_pattern(P_CALL, max_miss, H, MersenneTwister(seed + 1_000))
    x_traj, _, calls = NoisyReach.simulate_with_pattern(_sys, H, x0, pattern_K_wrapper, pattern, Kmat)
    trajectories[trial, :] = [state[1] for state in x_traj]
    call_counts[trial] = sum(Int.(calls))
  end
  stats = (
    mean = vec(mapslices_mean(trajectories)),
    min = vec(minimum(trajectories; dims = 1)),
    max = vec(maximum(trajectories; dims = 1)),
    median = vec(mapslices(median, trajectories; dims = 1))
  )
  final_diff = abs(stats.mean[end] - x1_ideal[end])
  return stats, mean(call_counts), std(call_counts), final_diff
end

function mapslices_mean(mat)
  return mapslices(mean, mat; dims = 1)
end

modes = [
  ("cr_p0.6_mm1", 1, 0),
  ("cr_p0.6_mm3", 3, 1_000),
]

pattern_results = Dict{String, Tuple{NamedTuple, Float64, Float64, Float64}}()
for (name, miss, offset) in modes
  stats, mean_calls, std_calls, final_diff = run_pattern(name, miss, offset)
  pattern_results[name] = (stats, mean_calls, std_calls, final_diff)
  println(@sprintf("%s: calls=%.1f±%.1f (%.1f%%), final diff=%.3f", name, mean_calls, std_calls, 100 * mean_calls / H, final_diff))
end

best_name, best_diff = let
  local best = modes[1][1]
  local best_val = pattern_results[best][4]
  for (name, _, _) in modes
    local candidate_val = pattern_results[name][4]
    if candidate_val < best_val
      best = name
      best_val = candidate_val
    end
  end
  (best, best_val)
end

best_stats, best_mean_calls, best_std_calls, _ = pattern_results[best_name]
println(@sprintf("Selected %s as best pattern (calls=%.1f±%.1f)", best_name, best_mean_calls, best_std_calls))

prob_stats, prob_mean_calls, prob_std_calls, _ = run_pattern("prob_cr_p0.6", nothing, 2_000)
println(@sprintf("prob_cr_p0.6: calls=%.1f±%.1f (%.1f%%)", prob_mean_calls, prob_std_calls, 100 * prob_mean_calls / H))

function run_threshold(theta::Float64, seed_offset::Int)
  trajectories = zeros(N, H + 1)
  calls = zeros(N)
  trigger_fn = (x, Km) -> NoisyReach.should_call_cloud_controldiff(x, Km, theta; compare = :scalar, σ_edge = SIGMA_EDGE, μ_edge = 0.0)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    x_traj, _, call_vec = NoisyReach.simulate_with_trigger(_sys, H, x0, pattern_K_wrapper, trigger_fn, Kmat)
    trajectories[trial, :] = [state[1] for state in x_traj]
    calls[trial] = sum(Int.(call_vec))
  end
  stats = (
    mean = vec(mapslices_mean(trajectories)),
    min = vec(minimum(trajectories; dims = 1)),
    max = vec(maximum(trajectories; dims = 1)),
    median = vec(mapslices(median, trajectories; dims = 1))
  )
  return stats, mean(calls), std(calls)
end

trigger_stats, trigger_mean_calls, trigger_std_calls = run_threshold(THETA, 5_000)
println(@sprintf("trigger θ=%.0f: calls=%.1f±%.1f (%.1f%%)", THETA, trigger_mean_calls, trigger_std_calls, 100 * trigger_mean_calls / H))

stats_list = [
  (name = "prob_cr_p0.6", stats = prob_stats),
  (name = "cr_p0.6_mm1", stats = pattern_results["cr_p0.6_mm1"][1]),
  (name = @sprintf("trigger θ=%.0f", THETA), stats = trigger_stats),
]

plt = plot(layout = (1, length(stats_list)), size = (1400, 400))
for (idx, entry) in enumerate(stats_list)
  plot!(plt[idx], tvec, x1_ideal, label = "Ideal x1", color = :forestgreen, linewidth = 2)
  plot!(plt[idx], tvec, entry.stats.mean, label = "Mean x1", color = :blue, linewidth = 2)
  plot!(plt[idx], tvec, entry.stats.max, label = "Max x1", color = :red, linewidth = 2, linestyle = :dash)
  plot!(plt[idx], tvec, entry.stats.min, label = "Min x1", color = :purple, linewidth = 2, linestyle = :dot)
  plot!(plt[idx], xlabel = "Time (s)", ylabel = "x1", title = entry.name, legend = :topright)
  xlims!(plt[idx], (0, 1.5))
end

savefig(plt, joinpath(@__DIR__, "x1_modes.png"))
println("Wrote experiments/triggers/x1_modes.png")
