# experiments/quick_order_test.jl
# Quick check to verify expected ordering when cloud noise is reduced
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra

# Local sigmas for this test
SIGMA_EDGE = 0.30
SIGMA_CLOUD = 0.0   # make cloud perfect

# small helper lifted from compare_hit_miss_vs_always.jl
struct RunMetrics2
  first_conv::Int
  final_state_norm::Float64
  control_energy::Float64
end

function run_trial_local(mode::Symbol, pattern::Vector{Bool}, seed::Int; H::Int=30)
  Random.seed!(seed)
  sys = benchmarks[:F1]
  hd = 0.02
  Dcₑ = 0.005
  Dcₔ = 0.04
  α = 0.5
  _sys, K = synthesize(sys, hd, Dcₑ, Dcₔ, α)
  x0 = fill(1000.0, size(_sys.A, 1))

  if mode == :pattern
    reset_cloud_state!(pattern)
    K_wrapper = function(Kmat, rest...)
      call_flag = isempty(rest) ? true : rest[1]
      return K_uncertain_with_pattern_flag(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
    end
    x, u, cloud_calls = simulate_with_pattern(_sys, H, x0, K_wrapper, pattern, K)
  elseif mode == :always
    K_gen = Kmat -> K_uncertain(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0)
    x, u = simulate(_sys, H, x0, K_gen, K)
    cloud_calls = [true for _ in 1:H]
  elseif mode == :all_cloud
    K_gen = Kmat -> K_uncertain(Kmat, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
    x, u = simulate(_sys, H, x0, K_gen, K)
    cloud_calls = [true for _ in 1:H]
  elseif mode == :oracle
    K_gen = Kmat -> K_certain(Kmat)
    x, u = simulate(_sys, H, x0, K_gen, K)
    cloud_calls = [true for _ in 1:H]
  else
    error("unknown mode")
  end

  fc = first_convergence(zeros(size(_sys.A,1)), x; threshold=0.01)
  first_conv = fc === nothing ? (H + 1) : fc
  final_state_norm = norm(x[end])
  control_energy = sum(norm(uk)^2 for uk in u)

  return RunMetrics2(first_conv, final_state_norm, control_energy)
end

# Run few trials and report means
pattern = [(i - 1) % 2 == 0 for i in 1:30]  # alternating
N = 50
modes = [:oracle, :all_cloud, :always, :pattern]
results = Dict(m => RunMetrics2[] for m in modes)
for t in 1:N
  seed = 1234 + t
  for m in modes
    push!(results[m], run_trial_local(m, pattern, seed; H=30))
  end
end

println("Quick order test with SIGMA_CLOUD=$(SIGMA_CLOUD), SIGMA_EDGE=$(SIGMA_EDGE)")
for m in modes
  finals = [r.final_state_norm for r in results[m]]
  println("Mode $(m): mean final = $(mean(finals)) ± $(std(finals))")
end
