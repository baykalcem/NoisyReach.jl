#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
try Pkg.instantiate() catch end

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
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
const H = 30
const N = 200

function trajectory_for_mode(_sys, K_gen, Kmat, x0, mode::Symbol, pattern=nothing)
  if mode == :pattern
    reset_cloud_state!(pattern)
    x, u, calls = simulate_with_pattern(_sys, H, x0, K_gen, pattern, Kmat)
  else
    x, u = simulate(_sys, H, x0, K_gen, Kmat)
  end
  # return vector of norms length H+1 (x[1]..x[H+1])
  return [norm(xk) for xk in x]
end

function run_and_collect(patt, name)
  trajs = Dict{Symbol, Matrix{Float64}}()
  modes = [:oracle, :all_cloud, :all_edge, :hybrid, :pattern]
  for m in modes
    trajs[m] = zeros(N, H+1)
  end

  for t in 1:N
    seed = 20251012 + t
    Random.seed!(seed)
    sys = benchmarks[:F1]
    hd = 0.02; Dcₑ = 0.005; Dcₔ = 0.04; α = 0.5
    _sys, Kmat = synthesize(sys, hd, Dcₑ, Dcₔ, α)
    x0 = fill(1000.0, size(_sys.A,1))

  # oracle
  K_oracle = K -> K_certain(K)
  trajs[:oracle][t, :] = trajectory_for_mode(_sys, K_oracle, Kmat, x0, :oracle)

    # all_cloud: cloud computes both rows
  K_ac = K -> K_uncertain(K, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
  trajs[:all_cloud][t, :] = trajectory_for_mode(_sys, K_ac, Kmat, x0, :all_cloud)

    # all_edge: edge computes both rows
  K_ae = K -> K_uncertain(K, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
  trajs[:all_edge][t, :] = trajectory_for_mode(_sys, K_ae, Kmat, x0, :all_edge)

    # hybrid: fresh edge+cloud each step (edge noise for edge, cloud noise for cloud)
  K_h = K -> K_uncertain(K, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0)
  trajs[:hybrid][t, :] = trajectory_for_mode(_sys, K_h, Kmat, x0, :hybrid)

    # pattern: use provided pattern, K wrapper accepts call flag
    reset_cloud_state!(patt)
    K_wrapper = function(Kmat, rest...)
      call_flag = isempty(rest) ? true : rest[1]
      return K_uncertain_with_pattern_flag(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
    end
  trajs[:pattern][t, :] = trajectory_for_mode(_sys, K_wrapper, Kmat, x0, :pattern, patt)
  end

  # compute mean and std over trials for each mode and time
  stats = Dict{Symbol, Tuple{Vector{Float64}, Vector{Float64}}}()
  for m in keys(trajs)
    mat = trajs[m]
    mean_traj = mapslices(mean, mat; dims=1)[:]
    std_traj = mapslices(std, mat; dims=1)[:]
    stats[m] = (mean_traj, std_traj)
  end

  # Plot
  tvec = 0:H
  plt = plot(title="Trajectory norms over time: $name", xlabel="time step", ylabel="||x||", legend=:topright)
  colors = Dict(:oracle=>:black, :all_cloud=>:blue, :all_edge=>:green, :hybrid=>:orange, :pattern=>:red)
  for m in [:oracle, :all_cloud, :all_edge, :hybrid, :pattern]
    mean_traj, std_traj = stats[m]
    plot!(tvec, mean_traj, ribbon=std_traj, label=string(m), color=colors[m])
  end
  out = joinpath(@__DIR__, "time_series_$(name).png")
  savefig(plt, out)
  println("Wrote $out")
end

top_patterns = Dict(
  "burst_2of4" => [((i-1) % 4) < 2 for i in 1:H],
  "alternating_2" => [(i-1) % 4 < 2 for i in 1:H],
  # constrained-random pattern will be created separately
  # "cr_p0.60_mm1" will use `cr_pat` defined below
  "every_1" => [(i-1) % 1 == 0 for i in 1:H]
)

# For constrained-random we will instantiate a fixed sample pattern per trial seed inside run_and_collect
# For simplicity, create a single deterministic constrained-random pattern with seed 42 for plotting
cr_pat = begin
  Random.seed!(42)
  make_constrained_random = (p_hit, max_miss, s) -> begin
    Random.seed!(s)
    pat = Bool[]; cur=0
    for i in 1:H
      if cur >= max_miss
        push!(pat, true); cur=0
      else
        hit = rand() < p_hit
        push!(pat, hit)
        cur = hit ? 0 : cur+1
      end
    end
    pat
  end
  make_constrained_random(0.60, 1, 42)
end

run_and_collect(top_patterns["burst_2of4"], "burst_2of4")
run_and_collect(top_patterns["alternating_2"], "alternating_2")
run_and_collect(cr_pat, "cr_p0.60_mm1")
run_and_collect(top_patterns["every_1"], "every_1")

println("Done time-series plots.")
