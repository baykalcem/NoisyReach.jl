module NoisyReach

export reach, get_error_bound, max_diam
include("reachability.jl")

export benchmarks
include("models.jl")

export int_expAs_B, simulate, synthesize, simulate_with_pattern
include("statespace.jl")

export plot_trajectories
include("plot.jl")

export unzip, normal_sample, iid_sample, seq_sample, K_certain, K_uncertain, K_uncertain_with_pattern, K_uncertain_with_pattern_flag, create_pattern, reset_cloud_state!, should_call_cloud, has_converged, first_convergence
include("helpers.jl")

end
