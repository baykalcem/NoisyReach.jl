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
const BASE_SEED = 70_000_000
const BETA_PROB = 1.0
const KAPPA_LOG = 0.02
const LAMBDA_EXP = 0.20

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

function trigger_fn_theta(theta)
  return (x, Km) -> begin
    K_nom = K_certain(Km)
    K_edge = K_uncertain(Km, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
    u_edge = -K_edge * x
    u_cloud = -K_nom * x
    return abs(u_edge[1] - u_cloud[1]) >= theta
  end
end

function run_random_mode(name::String, max_miss::Union{Int, Nothing}, seed_offset::Int)
  trajectories = zeros(N, H + 1)
  rmse_vals = zeros(N)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    pattern = gen_cr_pattern(P_CALL, max_miss, H, MersenneTwister(seed + 1_000))
    x_traj, _, _ = NoisyReach.simulate_with_pattern(_sys, H, x0, pattern_K_wrapper, pattern, Kmat)
    x1_vals = [state[1] for state in x_traj]
    trajectories[trial, :] = x1_vals
    rmse_vals[trial] = sqrt(mean((x1_vals .- x1_ideal) .^ 2))
  end
  stats = (
    mean = vec(mapslices_mean(trajectories)),
    min = vec(minimum(trajectories; dims = 1)),
    max = vec(maximum(trajectories; dims = 1)),
  )
  summary = (mean = mean(rmse_vals), std = std(rmse_vals), min = minimum(rmse_vals), max = maximum(rmse_vals))
  return stats, summary
end

function run_trigger_mode(theta::Float64, seed_offset::Int)
  trajectories = zeros(N, H + 1)
  rmse_vals = zeros(N)
  trigger = trigger_fn_theta(theta)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    x_traj, _, _ = NoisyReach.simulate_with_trigger(_sys, H, x0, pattern_K_wrapper, trigger, Kmat)
    x1_vals = [state[1] for state in x_traj]
    trajectories[trial, :] = x1_vals
    rmse_vals[trial] = sqrt(mean((x1_vals .- x1_ideal) .^ 2))
  end
  stats = (
    mean = vec(mapslices_mean(trajectories)),
    min = vec(minimum(trajectories; dims = 1)),
    max = vec(maximum(trajectories; dims = 1)),
  )
  summary = (mean = mean(rmse_vals), std = std(rmse_vals), min = minimum(rmse_vals), max = maximum(rmse_vals))
  return stats, summary
end

function adaptive_trigger_mode(label::String, prob_fn::Function, seed_offset::Int)
  trajectories = zeros(N, H + 1)
  rmse_vals = zeros(N)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    step = Ref(0)
    trigger_fn = (x, Km) -> begin
      step[] += 1
      d = abs(x[1] - x1_ideal[step[]])
      p = clamp(prob_fn(d), 0.0, 1.0)
      return rand() < p
    end
    x_traj, _, _ = NoisyReach.simulate_with_trigger(_sys, H, x0, pattern_K_wrapper, trigger_fn, Kmat)
    x1_vals = [state[1] for state in x_traj]
    trajectories[trial, :] = x1_vals
    rmse_vals[trial] = sqrt(mean((x1_vals .- x1_ideal) .^ 2))
  end
  stats = (
    mean = vec(mapslices_mean(trajectories)),
    min = vec(minimum(trajectories; dims = 1)),
    max = vec(maximum(trajectories; dims = 1)),
  )
  summary = (mean = mean(rmse_vals), std = std(rmse_vals), min = minimum(rmse_vals), max = maximum(rmse_vals))
  return stats, summary
end

function logistic_prob(d)
  return 1 / (1 + exp(-KAPPA_LOG * (d - BETA_PROB)))
end

function exponential_prob(d)
  return 1 - exp(-LAMBDA_EXP * max(d - BETA_PROB, 0))
end

function run_hybrid_mode(seed_offset::Int)
  trajectories = zeros(N, H + 1)
  rmse_vals = zeros(N)
  trigger_fn = (Km) -> K_uncertain(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    x_traj, _ = simulate(_sys, H, x0, trigger_fn, Kmat)
    x1_vals = [state[1] for state in x_traj]
    trajectories[trial, :] = x1_vals
    rmse_vals[trial] = sqrt(mean((x1_vals .- x1_ideal) .^ 2))
  end
  stats = (
    mean = vec(mapslices_mean(trajectories)),
    min = vec(minimum(trajectories; dims = 1)),
    max = vec(maximum(trajectories; dims = 1)),
  )
  summary = (mean = mean(rmse_vals), std = std(rmse_vals), min = minimum(rmse_vals), max = maximum(rmse_vals))
  return stats, summary
end

const MODES = [
  (name = "prob_cr_p0.6", kind = :random, max_miss = nothing, offset = 0.0),
  (name = "cr_p0.6_mm1", kind = :random, max_miss = 1, offset = 1_000.0),
  (name = "cr_p0.6_mm3", kind = :random, max_miss = 3, offset = 2_000.0),
  (name = "theta_1_6", kind = :trigger, theta = 1.6, offset = 3_000.0),
  (name = @sprintf("logistic κ=%.3f", KAPPA_LOG), kind = :adaptive, sample = logistic_prob, offset = 3_500.0),
  (name = @sprintf("exponential λ=%.3f", LAMBDA_EXP), kind = :adaptive, sample = exponential_prob, offset = 4_000.0),
]

results = []
for mode in MODES
  stats, summary = if mode.kind == :random
      run_random_mode(mode.name, mode.max_miss, round(Int, mode.offset))
    elseif mode.kind == :trigger
      run_trigger_mode(mode.theta, round(Int, mode.offset))
    else
      adaptive_trigger_mode(mode.name, mode.sample, round(Int, mode.offset))
    end
  push!(results, (name = mode.name, stats = stats, summary = summary))
  println(@sprintf("%s → mean RMSE=%.4f std=%.4f min=%.4f max=%.4f", mode.name, summary.mean, summary.std, summary.min, summary.max))
end

hybrid_stats, hybrid_summary = run_hybrid_mode(4_000)
println(@sprintf("Hybrid (edge+cloud) → mean RMSE=%.4f std=%.4f min=%.4f max=%.4f", hybrid_summary.mean,
  hybrid_summary.std, hybrid_summary.min, hybrid_summary.max))

plt = plot(layout = (2, 3), size = (1600, 900))
for (idx, entry) in enumerate(results)
  plot!(plt[idx], tvec, x1_ideal, label = "Ideal x₁", color = :forestgreen, linewidth = 2)
  plot!(plt[idx], tvec, entry.stats.mean, label = "Mean x₁", color = :blue, linewidth = 2, marker = :circle, markersize = 4, markerstrokewidth = 1)
  plot!(plt[idx], tvec, entry.stats.min, label = "Min x₁", color = :purple, linewidth = 1.5, linestyle = :dot, marker = :diamond, markersize = 3, markerstrokewidth = 0.5)
  plot!(plt[idx], tvec, entry.stats.max, label = "Max x₁", color = :red, linewidth = 1.5, linestyle = :dash, marker = :utriangle, markersize = 3, markerstrokewidth = 0.5)
  plot!(plt[idx], tvec, hybrid_stats.mean, label = "Hybrid mean", color = :orange, linewidth = 1, linestyle = :dashdot)
  plot!(plt[idx], tvec, hybrid_stats.min, label = "Hybrid min", color = :magenta, linewidth = 1, linestyle = :dot)
  plot!(plt[idx], tvec, hybrid_stats.max, label = "Hybrid max", color = :cyan, linewidth = 1, linestyle = :dash)
  plot!(plt[idx], xlabel = "Time (s)", ylabel = "x₁", title = entry.name, legend = :topright)
  xlims!(plt[idx], (0, 1.5))
end

out_png = joinpath(@__DIR__, "x1_selected_strategies.png")
savefig(plt, out_png)
println("Wrote $out_png")
