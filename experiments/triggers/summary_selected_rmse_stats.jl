#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))
try
  Pkg.instantiate()
catch
end

push!(LOAD_PATH, joinpath(@__DIR__, "..", "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra, Printf

const SIGMA_EDGE = 0.70
const SIGMA_CLOUD = 0.30
const Dc_e = 0.005
const Dc_c = 0.015
const hd = 0.02
const H = Int(round(1.5 / hd))
const N = 10_000
const P_CALL = 0.6
const THETA = 1.6
const BASE_SEED = 90_000_000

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
K_nom = K -> K_certain(K)
ref_traj, _ = simulate(_sys, H, x0, K_nom, Kmat)
x1_ref = [state[1] for state in ref_traj]

function rmse_from_traj(traj)
  x1_vals = [state[1] for state in traj]
  return sqrt(mean((x1_vals .- x1_ref) .^ 2))
end

function run_random_mode(max_miss::Union{Int, Nothing}, seed_offset::Int)
  rmse_vals = zeros(N)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    pattern = gen_cr_pattern(P_CALL, max_miss, H, MersenneTwister(seed + 1_000))
    x_traj, _, _ = NoisyReach.simulate_with_pattern(_sys, H, x0, pattern_K_wrapper, pattern, Kmat)
    rmse_vals[trial] = rmse_from_traj(x_traj)
  end
  return (
    mean = mean(rmse_vals),
    std = std(rmse_vals),
    median = median(rmse_vals),
    min = minimum(rmse_vals),
    max = maximum(rmse_vals),
  )
end

function run_theta_mode(theta::Float64, seed_offset::Int)
  trigger_fn = (x, Km) -> begin
    Knom = K_nom(Km)
    Ksample = K_uncertain(Km, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
    u_edge = -Ksample * x
    u_cloud = -Knom * x
    return abs(u_edge[1] - u_cloud[1]) >= theta
  end
  rmse_vals = zeros(N)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    x_traj, _, _ = NoisyReach.simulate_with_trigger(_sys, H, x0, pattern_K_wrapper, trigger_fn, Kmat)
    rmse_vals[trial] = rmse_from_traj(x_traj)
  end
  return (
    mean = mean(rmse_vals),
    std = std(rmse_vals),
    median = median(rmse_vals),
    min = minimum(rmse_vals),
    max = maximum(rmse_vals),
  )
end

function run_hybrid_mode(seed_offset::Int)
  rmse_vals = zeros(N)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    x_traj, _ = simulate(_sys, H, x0, (Km) -> K_uncertain(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0), Kmat)
    rmse_vals[trial] = rmse_from_traj(x_traj)
  end
  return (
    mean = mean(rmse_vals),
    std = std(rmse_vals),
    median = median(rmse_vals),
    min = minimum(rmse_vals),
    max = maximum(rmse_vals),
  )
end

modes = [
  (name = "Random 0.6", kind = :random, param = nothing, offset = 0),
  (name = "Random 0.6 MM1", kind = :random, param = 1, offset = 1_000),
  (name = "Random 0.6 MM2", kind = :random, param = 2, offset = 2_000),
  (name = "Threshold θ=1.6", kind = :trigger, param = THETA, offset = 3_000),
  (name = "Hybrid (edge+cloud)", kind = :hybrid, param = nothing, offset = 4_000),
]

println("mode,median_rmse,std_rmse,max_rmse,min_rmse")
for mode in modes
  summary = if mode.kind == :trigger
    run_theta_mode(mode.param, mode.offset)
  elseif mode.kind == :hybrid
    run_hybrid_mode(mode.offset)
  else
    run_random_mode(mode.param, mode.offset)
  end
  println(@sprintf("%s,%.4f,%.4f,%.4f,%.4f", mode.name, summary.median, summary.std, summary.max, summary.min))
end
