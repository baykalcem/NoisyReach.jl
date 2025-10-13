# experiments/compare_hit_miss_vs_always.jl
# Compare hit/miss pattern controller vs always-fresh cloud+edge controller
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach
using Random, Statistics, LinearAlgebra

# Tuning: use equal uncertainty for cloud and edge (restore original parity)
const SIGMA_EDGE = 0.70
const SIGMA_CLOUD = 0.30

# Metrics collected per run
struct RunMetrics
    first_conv::Int  # step index (1-based) where converged, H+1 if never
    final_state_norm::Float64
    control_energy::Float64
  edge_energy::Float64
  cloud_energy::Float64
  avg_cloud_calls::Float64
end

# Helper: run one simulation trial for a given mode and pattern
function run_trial(mode::Symbol, pattern::Vector{Bool}, seed::Int; H::Int=30)
  Random.seed!(seed)
  sys = benchmarks[:F1]
  hd = 0.02
  Dcₑ = 0.005
  Dcₔ = 0.04
  α = 0.5
  _sys, K = synthesize(sys, hd, Dcₑ, Dcₔ, α)
  x0 = fill(1000.0, size(_sys.A, 1))
  x_ref = zeros(size(_sys.A, 1))

  if mode == :pattern
    reset_cloud_state!(pattern)
    # K wrapper expecting explicit call_flag that simulate_with_pattern will pass
    K_wrapper = function(Kmat, rest...)
      call_flag = isempty(rest) ? true : rest[1]
      return K_uncertain_with_pattern_flag(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
    end
    x, u, cloud_calls = simulate_with_pattern(_sys, H, x0, K_wrapper, pattern, K)
  elseif mode == :oracle
    # oracle: no uncertainty at all (ideal controller)
    K_gen = Kmat -> K_certain(Kmat)
    x, u = simulate(_sys, H, x0, K_gen, K)
    cloud_calls = [true for _ in 1:H]
  elseif mode == :always
    # always-fresh cloud and edge gains: use original K_uncertain that returns both rows fresh
  # always: edge computes both channels (use edge uncertainty for both rows)
  K_gen = Kmat -> K_uncertain(Kmat, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
    x, u = simulate(_sys, H, x0, K_gen, K)
    # Build cloud_calls as all true (cloud always called)
    cloud_calls = [true for _ in 1:H]
  elseif mode == :all_cloud
    # All-cloud: both control channels are computed by the cloud and use the
    # cloud's uncertainty parameters (sigma2, mu2). Generate both rows using
    # the cloud noise model so this mode reflects full-cloud computation.
    K_gen = Kmat -> K_uncertain(Kmat, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
    x, u = simulate(_sys, H, x0, K_gen, K)
    cloud_calls = [true for _ in 1:H]
  else
    error("unknown mode: $mode")
  end

  # compute first convergence: first step k where x[k] is within threshold of x_ref
  # use has_converged on each x vector; first_convergence expects xs as a vector of vectors
  # Provide xs excluding x[1] if you want time to elapse; here we allow from x[1].
  fc = first_convergence(x_ref, x; threshold=0.01)
  first_conv = fc === nothing ? (H + 1) : fc

  # final state norm
  final_state_norm = norm(x[end])

  # cumulative control energy (sum of squared norms of u[k])
  control_energy = sum(norm(uk)^2 for uk in u)
  # channel-wise energies (assume at least 2 channels)
  edge_energy = sum((uk[1])^2 for uk in u)
  cloud_energy = length(u) > 0 && length(u[1]) >= 2 ? sum((uk[2])^2 for uk in u) : 0.0

  # average cloud calls (if cloud_calls is set)
  avg_cloud_calls = isempty(cloud_calls) ? 0.0 : mean(cloud_calls)

  # percent converged within horizon
  percent_converged = mean([m <= H for m in ([first_conv])]) * 100.0

  return RunMetrics(first_conv, final_state_norm, control_energy, edge_energy, cloud_energy, avg_cloud_calls)
end

# Compare across several patterns and the baseline
function compare_batch(N::Int=200, H::Int=30)
  patterns = Dict{
    String, Vector{Bool}
  }()
  patterns["every_3"] = [(i - 1) % 3 == 0 for i in 1:H]
  patterns["alternating_1"] = [(i - 1) % 2 == 0 for i in 1:H]
  patterns["burst_2"] = begin
    p = Bool[]
    for i in 1:H
      push!(p, ((i - 1) % 4) < 2)
    end
    p
  end

  # baseline always-fresh (no pattern) will be run as mode=:always

  rng_base = 12345

  all_results = Dict{String, Dict{Symbol,Vector{RunMetrics}}}()

  for (pname, patt) in patterns
    all_results[pname] = Dict(:pattern => RunMetrics[], :always => RunMetrics[], :all_cloud => RunMetrics[])
    for t in 1:N
      seed = rng_base + t
      # pattern mode
      push!(all_results[pname][:pattern], run_trial(:pattern, patt, seed; H=H))
      # always-fresh mode (baseline)
      push!(all_results[pname][:always], run_trial(:always, patt, seed; H=H))
      # all-cloud mode
      push!(all_results[pname][:all_cloud], run_trial(:all_cloud, patt, seed; H=H))
    end
  end

  # Print summary
  println("Comparison summary over $N trials, H=$H")
  for (pname, dict) in all_results
    println("\nPattern: $pname")
    for mode in (:pattern, :always, :all_cloud)
      metrics = dict[mode]
      firsts = [m.first_conv for m in metrics]
      finals = [m.final_state_norm for m in metrics]
      energies = [m.control_energy for m in metrics]
      percent_conv = mean([f <= H for f in firsts]) * 100.0
      println("  Mode: $(mode)")
      println("    first_conv (mean ± std): $(mean(firsts)) ± $(std(firsts))")
      println("    percent_converged: $(percent_conv)%")
      println("    final_state_norm (mean ± std): $(mean(finals)) ± $(std(finals))")
      println("    control_energy (mean ± std): $(mean(energies)) ± $(std(energies))")
      # per-channel energies
      edges = [m.edge_energy for m in metrics]
      clouds = [m.cloud_energy for m in metrics]
      println("    edge_energy (mean ± std): $(mean(edges)) ± $(std(edges))")
      println("    cloud_energy (mean ± std): $(mean(clouds)) ± $(std(clouds))")
      # average cloud calls (per trial)
      avg_calls = mean([m.avg_cloud_calls for m in metrics])
      println("    avg_cloud_calls per step: $(avg_calls)")
    end
  # Optionally print relative improvements (paired per-trial differences)
  det = dict[:always]
  pat = dict[:pattern]
  allc = dict[:all_cloud]
  # paired differences per trial (assumes same ordering and seeds)
  paired_pat_minus_always = [pat[i].final_state_norm - det[i].final_state_norm for i in 1:length(det)]
  paired_allc_minus_always = [allc[i].final_state_norm - det[i].final_state_norm for i in 1:length(det)]
  println("  Paired delta (pattern - always) mean ± std: $(mean(paired_pat_minus_always)) ± $(std(paired_pat_minus_always))")
  println("  Paired delta (all_cloud - always) mean ± std: $(mean(paired_allc_minus_always)) ± $(std(paired_allc_minus_always))")
    # Ranking modes by mean final_state_norm (lower is better)
    mode_means = Dict(mode => mean([m.final_state_norm for m in dict[mode]]) for mode in keys(dict))
    sorted_modes = sort(collect(mode_means), by = x -> x[2])
    println("  Ranking (best -> worst) by mean final_state_norm:")
    for (mode_name, val) in sorted_modes
      println("    $(mode_name): $(val)")
    end
  end
end

# Run compare with larger trials for better statistics
compare_batch()
