# Quick test for cloud hit/miss hold behavior
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach
using Random

Random.seed!(42)

# Small setup using benchmark F1 from models
sys = benchmarks[:F1]
hd = 0.02
Dcₑ = 0.005
Dcₔ = 0.04
α = 0.5

# Synthesize hybrid system with both delays
_sys, K = synthesize(sys, hd, Dcₑ, Dcₔ, α)

# Simulation length
H = 30
x0 = fill(1000.0, size(_sys.A, 1))

# Create every-3 pattern: hit, miss, miss, hit, miss, miss, ...
pattern = create_pattern(:every_n, 3, H)

# Reset and run simulation
reset_cloud_state!(pattern)
x, u, cloud_calls = simulate_with_pattern(_sys, H, x0, (K) -> -K_uncertain_with_pattern(K, 0.3, 0.2, 0.0, 0.0), pattern, K)

# Validate: when cloud_calls[k] == false, cloud component u[k][2] should equal previous cloud component
holds_ok = true
for k in 2:H
    if !cloud_calls[k]
        # expect hold: u[k][2] == u[k-1][2]
        if abs(u[k][2] - u[k-1][2]) > 1e-8
            println("Hold violation at step $k: u[$k][2] = $(u[k][2]), previous = $(u[k-1][2])")
            holds_ok = false
            break
        end
    end
end

if holds_ok
    println("TEST PASSED: Cloud input was held on misses as expected.")
else
    error("TEST FAILED: Cloud hold behavior did not match expectation.")
end
