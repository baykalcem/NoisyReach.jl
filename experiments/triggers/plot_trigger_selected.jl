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

thresholds = [1, 10, 25, 50, 100]

function trajectory_for_trigger(_sys, Kmat, x0, theta)
  trigger = (x, K) -> NoisyReach.should_call_cloud_controldiff(x, K, theta; compare=:scalar, σ_edge=SIGMA_EDGE, μ_edge=0.0)
  K_wrapper = function(Km, rest...)
    call_flag = isempty(rest) ? true : rest[1]
    return NoisyReach.K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
  end
  x, u, calls = NoisyReach.simulate_with_trigger(_sys, H, x0, K_wrapper, trigger, Kmat)
  return [norm(xx) for xx in x], calls
end

for theta in thresholds
  println("Generating plot for theta=", theta)
  # collect trajectories for oracle, hybrid, and trigger
  trajs = Dict(:oracle => zeros(N, H+1), :hybrid => zeros(N, H+1), :trigger => zeros(N, H+1))
  calls = Dict(:oracle => zeros(N), :hybrid => zeros(N), :trigger => zeros(N))
  for t in 1:N
    seed = 900000 + t
    Random.seed!(seed)
    sys = benchmarks[:F1]
    hd = 0.02; Dc_e = 0.005; Dc_c = 0.04; α = 0.5
    _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, α)
    x0 = fill(1000.0, size(_sys.A,1))

  # oracle
    K_oracle = K -> K_certain(K)
  trajs[:oracle][t, :] = [norm(xk) for xk in NoisyReach.simulate(_sys, H, x0, K_oracle, Kmat)[1]]
  calls[:oracle][t] = H

    # hybrid (edge fresh + cloud fresh each step)
    K_h = K -> K_uncertain(K, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0)
  trajs[:hybrid][t, :] = [norm(xk) for xk in NoisyReach.simulate(_sys, H, x0, K_h, Kmat)[1]]
  calls[:hybrid][t] = H

    # trigger policy
    trigger_traj, calls_vec = trajectory_for_trigger(_sys, Kmat, x0, theta)
    trajs[:trigger][t, :] = trigger_traj
    calls[:trigger][t] = sum(Int.(calls_vec))
  end

  # compute mean/std and plot with overlays
  stats = Dict{Symbol, Tuple{Vector{Float64}, Vector{Float64}}}()
  final_stats = Dict{Symbol, Tuple{Float64, Float64}}()
  calls_stats = Dict{Symbol, Tuple{Float64, Float64}}()
  for (k, mat) in trajs
    mean_tr = mapslices(mean, mat; dims=1)[:]
    std_tr = mapslices(std, mat; dims=1)[:]
    stats[k] = (mean_tr, std_tr)
    final_stats[k] = (mean_tr[end], std_tr[end])
    calls_stats[k] = (mean(calls[k]), std(calls[k]))
  end
  tvec = 0:H
  plt = plot(title = "Trigger θ=$(theta): mean ||x|| over time", xlabel="time step", ylabel="||x||", legend=:topright)
  colors = Dict(:oracle=>:black, :hybrid=>:orange, :trigger=>:red)
  for m in [:oracle, :hybrid, :trigger]
    mean_traj, std_traj = stats[m]
  mf, sf = final_stats[m]
  mc, sc = calls_stats[m]
  call_pct = 100.0 * mc / H
  over50 = mc > (H / 2)
  over50_str = over50 ? " [>50%]" : ""
  lbl = @sprintf("%s (final=%.1f±%.1f, calls=%.1f±%.1f, %.1f%%)%s", string(m), mf, sf, mc, sc, call_pct, over50_str)
    plot!(tvec, mean_traj, ribbon=std_traj, label=lbl, color=colors[m])
  end
  out = joinpath(@__DIR__, "trigger_theta_$(theta).png")
  savefig(plt, out)
  println("Wrote $out")
end

println("Done generating trigger plots.")
