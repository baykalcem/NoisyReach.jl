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

function gen_decay_cr_pattern(p::Float64, max_miss::Int, H::Int, rng::AbstractRNG; p_end::Float64=0.2, decay_pow::Float64=1.0)
  @assert 0.0 <= p_end <= p <= 1.0 "p_end must be between 0 and p"
  @assert decay_pow > 0.0 "decay_pow must be positive"

  patt = Bool[]
  miss_count = 0
  for i in 1:H
    if miss_count >= max_miss
      push!(patt, true)
      miss_count = 0
      continue
    end

    τ = (i - 1) / (H - 1 > 0 ? (H - 1) : 1)
    p_t = p_end + (p - p_end) * (1.0 - τ^decay_pow)
    p_t = clamp(p_t, p_end, p)

    hit = rand(rng) < p_t
    push!(patt, hit)
    miss_count = hit ? 0 : miss_count + 1
  end
  return patt
end

function trajectory_for_mode(_sys, K_gen, Kmat, x0, mode::Symbol, pattern=nothing)
  if mode == :pattern
    reset_cloud_state!(pattern)
    x, u, calls = simulate_with_pattern(_sys, H, x0, K_gen, pattern, Kmat)
  else
    x, u = simulate(_sys, H, x0, K_gen, Kmat)
  end
  return [norm(xk) for xk in x]
end

function run_decay_plot()
  decay_pends = [0.2]
  decay_pows = Dict(:concave=>0.5, :linear=>1.0, :convex=>2.0)

  for p_end in decay_pends
    for (label, pow) in decay_pows
      modes = [:oracle, :all_cloud, :decay]
      trajs = Dict{Symbol, Matrix{Float64}}()
      for m in modes
        trajs[m] = zeros(N, H+1)
      end

      for t in 1:N
        seed = 20251012 + t
        rng = MersenneTwister(seed)
        sys = benchmarks[:F1]
        hd = 0.02; Dcₑ = 0.005; Dcₔ = 0.04; α = 0.5
        _sys, Kmat = synthesize(sys, hd, Dcₑ, Dcₔ, α)
        x0 = fill(1000.0, size(_sys.A,1))

        # oracle
        K_oracle = K -> K_certain(K)
        trajs[:oracle][t, :] = trajectory_for_mode(_sys, K_oracle, Kmat, x0, :oracle)

        # all_cloud
        K_ac = K -> K_uncertain(K, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
        trajs[:all_cloud][t, :] = trajectory_for_mode(_sys, K_ac, Kmat, x0, :all_cloud)

  # decay pattern for this pow (start p = 0.8)
  patt = gen_decay_cr_pattern(0.8, 1, H, MersenneTwister(seed + 1000); p_end=p_end, decay_pow=pow)
        reset_cloud_state!(patt)
        K_wrapper = function(Km, rest...)
          call_flag = isempty(rest) ? true : rest[1]
          return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
        end
        trajs[:decay][t, :] = trajectory_for_mode(_sys, K_wrapper, Kmat, x0, :pattern, patt)
      end

      # compute stats
      stats = Dict{Symbol, Tuple{Vector{Float64}, Vector{Float64}}}()
      for m in keys(trajs)
        mat = trajs[m]
        mean_traj = mapslices(mean, mat; dims=1)[:]
        std_traj = mapslices(std, mat; dims=1)[:]
        stats[m] = (mean_traj, std_traj)
      end

      tvec = 0:H
      colors = Dict(:oracle=>:black, :all_cloud=>:blue, :decay=>:red)
  plt = plot(title="Decay p_end=$(p_end) pow=$(pow) (p_start=0.8)", xlabel="time step", ylabel="||x||", legend=:topright)
      for m in [:oracle, :all_cloud, :decay]
        mean_traj, std_traj = stats[m]
        plot!(plt, tvec, mean_traj, ribbon=std_traj, label=string(m), color=colors[m])
      end
  pow_str = replace(string(pow), "." => "_")
  out = joinpath(@__DIR__, "time_series_decay_p70_p$(Int(round(p_end*100)))_pow$(pow_str).png")
      savefig(plt, out)
      println("Wrote $out")
    end
  end
end

run_decay_plot()
