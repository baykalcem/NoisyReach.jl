# Quick test for cloud hit/miss hold behavior
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach
using Random

function run_test_cloud_pattern()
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

    # Create every-3 pattern inline: hit, miss, miss, hit, miss, miss, ...
    pattern = [(i - 1) % 3 == 0 for i in 1:H]

    # Reset and run simulation
        reset_cloud_state!(pattern)
        # Provide a K wrapper that accepts an explicit call_flag so the simulator controls
        # when the cloud is called without relying on global state synchronization.
            K_wrapper = function(Kmat, rest...)
                call_flag = isempty(rest) ? true : rest[1]
                return K_uncertain_with_pattern_flag(Kmat, 0.3, 0.2, 0.0, 0.0, call_flag)
            end
        x, u, cloud_calls = simulate_with_pattern(_sys, H, x0, K_wrapper, pattern, K)

    # Validate: when cloud_calls[k] == false, cloud component u[k][2] should equal previous cloud component
    holds_ok = true
    for k in 2:H
        if !cloud_calls[k]
            # expect hold: u[k][2] == u[k-1][2]
                println("step=$k cloud_call=$(cloud_calls[k]) u[k][2]=$(u[k][2]) u[k-1][2]=$(u[k-1][2])")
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
end

run_test_cloud_pattern()
