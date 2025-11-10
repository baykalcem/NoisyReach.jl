#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
try Pkg.instantiate() catch end

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra, Printf

# Lightweight plotting only for final selected patterns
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
const N_search = 200
const N_plot = 200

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

function eval_pattern(p_start, p_end, pow, max_miss)
  finals = Float64[]
  call_counts = Int[]
  for t in 1:N_search
    seed = 500000 + t
    rng = MersenneTwister(seed)
    sys = benchmarks[:F1]
    hd = 0.02; Dc_e = 0.005; Dc_c = 0.04; α = 0.5
    _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, α)
    x0 = fill(1000.0, size(_sys.A,1))

    patt = gen_decay_cr_pattern(p_start, max_miss, H, MersenneTwister(seed + 1000); p_end=p_end, decay_pow=pow)
    reset_cloud_state!(patt)
    K_wrapper = function(Km, rest...)
      call_flag = isempty(rest) ? true : rest[1]
      return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
    end
    x_p, u_p, calls = simulate_with_pattern(_sys, H, x0, K_wrapper, patt, Kmat)
    push!(finals, norm(x_p[end]))
    push!(call_counts, count(x->x, calls))
  end
  return mean(finals), std(finals), mean(call_counts), std(call_counts)
end

# grids
p_starts = [0.6, 0.7, 0.8, 0.9]
p_ends = [0.1, 0.2, 0.3, 0.4]
pow_vals = [0.5, 1.0, 2.0]
max_miss_vals = [1,2,3]

results = []
for p_start in p_starts, p_end in p_ends, pow in pow_vals, mm in max_miss_vals
  # ensure p_end < p_start
  if p_end >= p_start
    continue
  end
  @printf("Evaluating p_start=%.2f p_end=%.2f pow=%.2f max_miss=%d\n", p_start, p_end, pow, mm)
  mean_f, std_f, mean_calls, std_calls = eval_pattern(p_start, p_end, pow, mm)
  push!(results, (p_start=p_start, p_end=p_end, pow=pow, max_miss=mm, mean_final=mean_f, std_final=std_f, mean_calls=mean_calls, std_calls=std_calls))
end

# Save full summary
using DelimitedFiles
summary_file = joinpath(@__DIR__, "decay_search_pstart_summary.csv")
open(summary_file, "w") do io
  println(io, "p_start,p_end,pow,max_miss,mean_final,std_final,mean_calls,std_calls")
  for r in results
    println(io, @sprintf("%.3f,%.3f,%.3f,%d,%.6f,%.6f,%.3f,%.3f", r.p_start, r.p_end, r.pow, r.max_miss, r.mean_final, r.std_final, r.mean_calls, r.std_calls))
  end
end
println("Wrote summary to $summary_file")

# Filter: require at least 50% reduction in calls
candidates = filter(r -> r.mean_calls <= H*0.5, results)
println("Candidates (>=50% call reduction): ", length(candidates))

# Sort by mean_final ascending
sorted_candidates = sort(candidates, by = r -> r.mean_final)

# pick top 3 overall
topk = sorted_candidates[1:min(3, length(sorted_candidates))]
println("Top candidates overall:")
for r in topk
  @printf("p_start=%.2f p_end=%.2f pow=%.2f mm=%d mean_final=%.3f mean_calls=%.2f\n", r.p_start, r.p_end, r.pow, r.max_miss, r.mean_final, r.mean_calls)
end

# Produce plots for topk
for r in topk
  patt_label = @sprintf("pstart%d_pend%d_pow%s_mm%d", Int(round(r.p_start*100)), Int(round(r.p_end*100)), replace(string(r.pow), "."=>"_"), r.max_miss)
  modes = [:oracle, :all_cloud, :pattern]
  trajs = Dict{Symbol, Matrix{Float64}}()
  for m in modes
    trajs[m] = zeros(N_plot, H+1)
  end

  for t in 1:N_plot
    seed = 600000 + t
    rng = MersenneTwister(seed)
    sys = benchmarks[:F1]
    hd = 0.02; Dc_e = 0.005; Dc_c = 0.04; α = 0.5
    _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, α)
    x0 = fill(1000.0, size(_sys.A,1))

    K_oracle = K -> K_certain(K)
    trajs[:oracle][t, :] = [norm(xk) for xk in simulate(_sys, H, x0, K_oracle, Kmat)[1]]

    K_ac = K -> K_uncertain(K, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
    trajs[:all_cloud][t, :] = [norm(xk) for xk in simulate(_sys, H, x0, K_ac, Kmat)[1]]

    patt = gen_decay_cr_pattern(r.p_start, r.max_miss, H, MersenneTwister(seed + 1000); p_end=r.p_end, decay_pow=r.pow)
    reset_cloud_state!(patt)
    K_wrapper = function(Km, rest...)
      call_flag = isempty(rest) ? true : rest[1]
      return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
    end
    trajs[:pattern][t, :] = [norm(xk) for xk in simulate_with_pattern(_sys, H, x0, K_wrapper, patt, Kmat)[1]]
  end

  stats = Dict{Symbol, Tuple{Vector{Float64}, Vector{Float64}}}()
  for m in keys(trajs)
    mat = trajs[m]
    mean_traj = mapslices(mean, mat; dims=1)[:]
    std_traj = mapslices(std, mat; dims=1)[:]
    stats[m] = (mean_traj, std_traj)
  end

  tvec = 0:H
  plt = plot(title=string("Top pattern: ", patt_label), xlabel="time step", ylabel="||x||", legend=:topright)
  colors = Dict(:oracle=>:black, :all_cloud=>:blue, :pattern=>:red)
  for m in [:oracle, :all_cloud, :pattern]
    mean_traj, std_traj = stats[m]
    plot!(plt, tvec, mean_traj, ribbon=std_traj, label=string(m), color=colors[m])
  end
  out = joinpath(@__DIR__, string("top_pstart_", patt_label, ".png"))
  savefig(plt, out)
  println("Wrote plot for top candidate: $out")
end

println("Done.")
