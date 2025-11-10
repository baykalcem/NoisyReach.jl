# experiments/order_smallx0.jl
# Multi-pattern focused ordering test: smaller initial state, longer horizon
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra

# Parameters tuned for clearer ordering
const SIGMA_EDGE = 0.30
const SIGMA_CLOUD = SIGMA_EDGE
const H = 100
const N = 200
const x0_value = 10.0

function run_trial_local(mode::Symbol, seed::Int; pattern::Union{Vector{Bool}, Nothing}=nothing)
  Random.seed!(seed)
  sys = benchmarks[:F1]
  hd = 0.02
  Dcₑ = 0.005
  Dcₔ = 0.04
  α = 0.5
  _sys, K = synthesize(sys, hd, Dcₑ, Dcₔ, α)
  x0 = fill(x0_value, size(_sys.A, 1))

  if mode == :pattern
    if pattern === nothing
      error("pattern must be provided for mode :pattern")
    end
    reset_cloud_state!(pattern)
    K_wrapper = function(Kmat, rest...)
      call_flag = isempty(rest) ? true : rest[1]
      return K_uncertain_with_pattern_flag(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
    end
    x, u, cloud_calls = simulate_with_pattern(_sys, H, x0, K_wrapper, pattern, K)
  elseif mode == :always
  # always: edge computes both channels (use edge uncertainty for both rows)
  K_gen = Kmat -> K_uncertain(Kmat, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
    x, u = simulate(_sys, H, x0, K_gen, K)
  elseif mode == :all_cloud
    K_gen = Kmat -> K_uncertain(Kmat, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
    x, u = simulate(_sys, H, x0, K_gen, K)
  elseif mode == :oracle
    K_gen = Kmat -> K_certain(Kmat)
    x, u = simulate(_sys, H, x0, K_gen, K)
  else
    error("unknown mode")
  end

  final_state_norm = norm(x[end])
  return final_state_norm
end

patterns = Dict(
  "every_2" => [(i - 1) % 2 == 0 for i in 1:H],
  "every_3" => [(i - 1) % 3 == 0 for i in 1:H],
  "alternating_1" => [(i - 1) % 2 == 0 for i in 1:H],
  "burst_2" => begin p = Bool[]; for i in 1:H push!(p, ((i - 1) % 4) < 2) end; p end,
  "random50" => nothing
)

modes = [:oracle, :all_cloud, :always, :pattern]

println("Focused multi-pattern ordering test: SIGMA_CLOUD=$(SIGMA_CLOUD), SIGMA_EDGE=$(SIGMA_EDGE), x0=$(x0_value), H=$(H), N=$(N)")
for (pname, patt) in patterns
  println("\nPattern: $pname")
  results = Dict(m => Float64[] for m in modes)
  for t in 1:N
    seed = 20250922 + t
    if pname == "random50"
      Random.seed!(seed)
      patt_local = [rand() < 0.5 for _ in 1:H]
    else
      patt_local = patt
    end
    for m in modes
      if m == :pattern
        push!(results[m], run_trial_local(m, seed; pattern=patt_local))
      else
        push!(results[m], run_trial_local(m, seed))
      end
    end
  end

  for m in modes
    finals = results[m]
    println("  Mode $(m): mean final = $(mean(finals)) ± $(std(finals))")
  end
  mode_means = Dict(m => mean(results[m]) for m in modes)
  sorted = sort(collect(mode_means), by=x->x[2])
  println("  Ranking best->worst:")
  for (m,v) in sorted
    println("    $(m): $(v)")
  end
end
