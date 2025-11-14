#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
try Pkg.instantiate() catch end

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra, Printf
using DelimitedFiles

const SIGMA_EDGE = 0.70
const SIGMA_CLOUD = 0.30
const Dc_e = 0.005
const Dc_c = 0.015
const hd = 0.02
const H = 1000
const N = 100

function per_state_rmse_vec(x_traj)
  X = hcat(x_traj...)
  return sqrt.(mean(X .^ 2; dims=2))[:]
end

modes = Dict(
  "all_edge" => (K->K_uncertain(K, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)),
  "all_cloud" => (K->K_uncertain(K, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)),
  "hybrid" => (K->K_uncertain(K, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0))
)

per_state_accum = Dict(m => zeros(0) for m in keys(modes))
per_state_sqacc = Dict(m => zeros(0) for m in keys(modes))

for t in 1:N
  seed = 13_000_000 + t
  Random.seed!(seed)
  sys = benchmarks[:F1]
  _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
  x0 = fill(1000.0, size(_sys.A,1))
  for (m, Kf) in modes
    x_traj, _ = simulate(_sys, H, x0, Kf, Kmat)
    vec = per_state_rmse_vec(x_traj)
    if length(per_state_accum[m]) == 0
      per_state_accum[m] = zeros(length(vec))
      per_state_sqacc[m] = zeros(length(vec))
    end
    per_state_accum[m] .+= vec
    per_state_sqacc[m] .+= vec .^ 2
  end
end

# compute mean/std per state
out_summary = joinpath(@__DIR__, "per_state_rmse_means.csv")
open(out_summary, "w") do io
  println(io, "mode,state_index,mean_rmse,std_rmse")
  for m in keys(modes)
    mean_vec = per_state_accum[m] ./ N
    std_vec = sqrt.(max.(0.0, per_state_sqacc[m] ./ N .- mean_vec .^ 2))
    for i in 1:length(mean_vec)
      println(io, @sprintf("%s,%d,%.6e,%.6e", m, i, mean_vec[i], std_vec[i]))
    end
  end
end

println("Wrote $out_summary")

for m in keys(modes)
  mean_vec = per_state_accum[m] ./ N
  println("Mode: ", m)
  println(@sprintf("  per-state mean RMSE range: [%.6e, %.6e]", minimum(mean_vec), maximum(mean_vec)))
  first8 = mean_vec[1:min(end,8)]
  formatted = join(map(x -> @sprintf("%.6e", x), first8), ", ")
  println(@sprintf("  example first 8 states: %s", formatted))
end
