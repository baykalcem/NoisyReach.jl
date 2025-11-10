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

# Trigger sweep: thresholds on the absolute difference of the cloud-channel
# between edge and nominal cloud control.
thresholds = [0.0, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]

function eval_threshold(θ)
  finals = Float64[]
  calls = Int[]
  for t in 1:N
    seed = 700000 + t
    rng = MersenneTwister(seed)
    sys = benchmarks[:F1]
    hd = 0.02; Dc_e = 0.005; Dc_c = 0.04; α = 0.5
    _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, α)
    x0 = fill(1000.0, size(_sys.A,1))

  trigger = (x, K) -> NoisyReach.should_call_cloud_controldiff(x, K, θ; compare=:scalar, σ_edge=SIGMA_EDGE, μ_edge=0.0)

    # wrapper: K_uncertain_with_pattern_flag accepts call_flag as last arg
    K_wrapper = function(Km, rest...)
      call_flag = isempty(rest) ? true : rest[1]
      return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
    end

  x_p, u_p, calls_vec = NoisyReach.simulate_with_trigger(_sys, H, x0, K_wrapper, trigger, Kmat)
    push!(finals, norm(x_p[end]))
    push!(calls, count(x->x, calls_vec))
  end
  return mean(finals), std(finals), mean(calls), std(calls)
end

results = []
for θ in thresholds
  @printf("Evaluating threshold θ=%.3g\n", θ)
  mf, sf, mc, sc = eval_threshold(θ)
  push!(results, (θ=θ, mean_final=mf, std_final=sf, mean_calls=mc, std_calls=sc))
end

# Save CSV
using DelimitedFiles
csv_out = joinpath(@__DIR__, "trigger_search_results.csv")
open(csv_out, "w") do io
  println(io, "theta,mean_final,std_final,mean_calls,std_calls")
  for r in results
    println(io, @sprintf("%.6g,%.6f,%.6f,%.3f,%.3f", r.θ, r.mean_final, r.std_final, r.mean_calls, r.std_calls))
  end
end
println("Wrote $csv_out")

# Pick good thresholds that reduce calls by at least 40% and have low error
baseline_calls = H # all_cloud baseline uses H calls
candidates = filter(r -> r.mean_calls <= baseline_calls * 0.6, results)
sorted = sort(candidates, by = r -> r.mean_final)
top = sorted[1:min(3, length(sorted))]
println("Selected top thresholds:")
for r in top
  @printf("θ=%.3g mean_final=%.3f mean_calls=%.2f\n", r.θ, r.mean_final, r.mean_calls)
end

# For each top threshold produce a time-series plot (oracle, all_cloud, trigger)
for r in top
  label = @sprintf("trigger_theta_%.3g", r.θ)
  modes = [:oracle, :all_cloud, :trigger]
  trajs = Dict{Symbol, Matrix{Float64}}()
  for m in modes
    trajs[m] = zeros(N, H+1)
  end

  for t in 1:N
    seed = 800000 + t
    rng = MersenneTwister(seed)
    sys = benchmarks[:F1]
    hd = 0.02; Dc_e = 0.005; Dc_c = 0.04; α = 0.5
    _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, α)
    x0 = fill(1000.0, size(_sys.A,1))

    K_oracle = K -> K_certain(K)
    trajs[:oracle][t, :] = [norm(xk) for xk in simulate(_sys, H, x0, K_oracle, Kmat)[1]]

    K_ac = K -> K_uncertain(K, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
    trajs[:all_cloud][t, :] = [norm(xk) for xk in simulate(_sys, H, x0, K_ac, Kmat)[1]]

  trigger = (x, K) -> NoisyReach.should_call_cloud_controldiff(x, K, r.θ; compare=:scalar, σ_edge=SIGMA_EDGE, μ_edge=0.0)
    K_wrapper = function(Km, rest...)
      call_flag = isempty(rest) ? true : rest[1]
      return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
    end
  trajs[:trigger][t, :] = [norm(xk) for xk in NoisyReach.simulate_with_trigger(_sys, H, x0, K_wrapper, trigger, Kmat)[1]]
  end

  # compute stats and plot
  stats = Dict{Symbol, Tuple{Vector{Float64}, Vector{Float64}}}()
  for m in keys(trajs)
    mat = trajs[m]
    mean_traj = mapslices(mean, mat; dims=1)[:]
    std_traj = mapslices(std, mat; dims=1)[:]
    stats[m] = (mean_traj, std_traj)
  end

  tvec = 0:H
  plt = plot(title=string("Trigger θ=", r.θ), xlabel="time step", ylabel="||x||", legend=:topright)
  colors = Dict(:oracle=>:black, :all_cloud=>:blue, :trigger=>:red)
  for m in [:oracle, :all_cloud, :trigger]
    mean_traj, std_traj = stats[m]
    plot!(tvec, mean_traj, ribbon=std_traj, label=string(m), color=colors[m])
  end
  out = joinpath(@__DIR__, string("trigger_plot_", replace(string(r.θ), "."=>"_"), ".png"))
  savefig(plt, out)
  println("Wrote $out")
end

println("Done trigger sweep.")
