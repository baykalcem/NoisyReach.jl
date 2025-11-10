# experiments/variance_analysis.jl
# Compute per-step std dev of cloud control channel across modes to explain ordering
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra

SIGMA_EDGE = 0.30
SIGMA_CLOUD = 0.05
N = 200
H = 30
pattern = [(i - 1) % 2 == 0 for i in 1:H]

modes = [:pattern, :always, :all_cloud]
cloud_u_vals = Dict(m => zeros(N, H) for m in modes)

for t in 1:N
  seed = 1000 + t
  # pattern
  Random.seed!(seed)
  reset_cloud_state!(pattern)
  K_wrapper = function(Kmat, rest...)
    call_flag = isempty(rest) ? true : rest[1]
    return K_uncertain_with_pattern_flag(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
  end
  sys = benchmarks[:F1]
  _sys, K = synthesize(sys, 0.02, 0.005, 0.04, 0.5)
  x0 = fill(1000.0, size(_sys.A, 1))
  x, u, cloud_calls = simulate_with_pattern(_sys, H, x0, K_wrapper, pattern, K)
  for k in 1:H
    cloud_u_vals[:pattern][t, k] = length(u[k]) >= 2 ? u[k][2] : 0.0
  end

  # always
  Random.seed!(seed)
  K_gen = Kmat -> K_uncertain(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0)
  x, u = simulate(_sys, H, x0, K_gen, K)
  for k in 1:H
    cloud_u_vals[:always][t, k] = length(u[k]) >= 2 ? u[k][2] : 0.0
  end

  # all_cloud
  Random.seed!(seed)
  K_gen = Kmat -> K_uncertain(Kmat, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
  x, u = simulate(_sys, H, x0, K_gen, K)
  for k in 1:H
    cloud_u_vals[:all_cloud][t, k] = length(u[k]) >= 2 ? u[k][2] : 0.0
  end
end

# compute per-step std and mean std across steps
for m in modes
  per_step_std = [std(cloud_u_vals[m][:, k]) for k in 1:H]
  println("Mode: $(m)")
  println("  mean per-step std of cloud channel: ", mean(per_step_std))
  println("  per-step std (first 10): ", per_step_std[1:10])
end

# Also print average control energy to relate variance to performance
for m in modes
  energies = Float64[]
  for t in 1:N
    # Recompute one trial to get energies
    seed = 1000 + t
    Random.seed!(seed)
    _sys, K = synthesize(benchmarks[:F1], 0.02, 0.005, 0.04, 0.5)
    x0 = fill(1000.0, size(_sys.A, 1))
    if m == :pattern
      reset_cloud_state!(pattern)
      K_wrapper = function(Kmat, rest...)
        call_flag = isempty(rest) ? true : rest[1]
        return K_uncertain_with_pattern_flag(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
      end
      x, u, _ = simulate_with_pattern(_sys, H, x0, K_wrapper, pattern, K)
    elseif m == :always
      K_gen = Kmat -> K_uncertain(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0)
      x, u = simulate(_sys, H, x0, K_gen, K)
    else
      K_gen = Kmat -> K_uncertain(Kmat, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
      x, u = simulate(_sys, H, x0, K_gen, K)
    end
    push!(energies, sum(norm(uk)^2 for uk in u))
  end
  println("Mode $(m) mean control energy = ", mean(energies))
end
