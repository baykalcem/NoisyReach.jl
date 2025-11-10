using QuadGK: quadgk
using LinearAlgebra: I, ℯ, kron
using ControlSystemsBase: ss, lqr, Continuous, Discrete, StateSpace
using QuadGK: quadgk
using LinearAlgebra: I, ℯ, kron
using ControlSystemsBase: ss, lqr, Continuous, Discrete, StateSpace

"""Compute integral of exp(A*s)*B over [lo, hi]."""
function int_expAs_B(A::AbstractMatrix, B::AbstractMatrix, lo::Real, hi::Real)
  return first(quadgk(s -> exp(A * s) * B, lo, hi))
end

"""Simple discrete simulation: returns x, u"""
function simulate(sys::StateSpace, H::Integer, x0::AbstractVector, K, args...)
  x = Vector{Vector{Float64}}(undef, H + 1)
  u = Vector{Vector{Float64}}(undef, H)

  x[1] = x0
  for k in 1:H
    u_k = let
      tmp = try
        -K(args...) * x[k]
      catch err
        rethrow(err)
      end
      isa(tmp, AbstractVector) ? tmp : [tmp]
    end
    if any(ismissing.(u_k))
      u[k] = k == 1 ? zeros(size(u_k)) : u[k-1]
    else
      u[k] = u_k
    end
    x[k+1] = sys.A * x[k] + sys.B * u[k]
  end
  return x, u
end

"""Simulate with fixed hit/miss pattern for cloud calls. Returns x,u,cloud_calls."""
function simulate_with_pattern(sys::StateSpace, H::Integer, x0::AbstractVector, K, pattern::Vector{Bool}, args...)
  reset_cloud_state!(pattern)
  x = Vector{Vector{Float64}}(undef, H + 1)
  u = Vector{Vector{Float64}}(undef, H)
  cloud_calls = Vector{Bool}(undef, H)

  x[1] = x0
  for k in 1:H
    # Ask the shared cloud-state which step is a call (advances the global index),
    # record it, then roll the index back one so the controller generator
    # (which will call should_call_cloud() itself) observes the same position
    # and advances it in its own call. This keeps both sides synchronized.
    # Determine whether this timestep should call the cloud according to the pattern.
    # We pass this explicit `call_flag` into the controller generator so it can
    # decide whether to compute a fresh cloud input or hold the previous one.
    call_flag = should_call_cloud()
    cloud_calls[k] = call_flag
    u_k = let
      # Prefer calling K with the explicit call_flag if the wrapper supports it.
      tmp = try
        -K(args..., call_flag) * x[k]
      catch err
        # Fallback for older K generators that don't accept the flag: call without it.
        -K(args...) * x[k]
      end
      isa(tmp, AbstractVector) ? tmp : [tmp]
    end
    if any(ismissing.(u_k))
      u[k] = k == 1 ? zeros(size(u_k)) : u[k-1]
    else
      # Enforce held cloud input on misses: if the controller generator returned
      # gains but the pattern says the cloud was not called, use the previously
      # applied cloud input value for the second control channel.
      if !call_flag && k > 1 && length(u_k) >= 2
        u_k2 = copy(u_k)
        u_k2[2] = u[k-1][2]
        u[k] = u_k2
      else
        u[k] = u_k
      end
    end
    x[k+1] = sys.A * x[k] + sys.B * u[k]
  end
  return x, u, cloud_calls
end

"""Simulate using a trigger function to decide cloud calls.
trigger_fn should be a function (x, Kmat) -> Bool that returns true when
the cloud should be called this step. The simulator enforces hold-on-miss
semantics for the cloud channel (same as simulate_with_pattern).
"""
function simulate_with_trigger(sys::StateSpace, H::Integer, x0::AbstractVector, K, trigger_fn::Function, Kmat, args...)
  x = Vector{Vector{Float64}}(undef, H + 1)
  u = Vector{Vector{Float64}}(undef, H)
  cloud_calls = Vector{Bool}(undef, H)

  x[1] = x0
  for k in 1:H
    # determine whether to call cloud using the trigger function (doesn't advance any global pattern index)
    call_flag = try
      trigger_fn(x[k], Kmat)
    catch err
      rethrow(err)
    end
    cloud_calls[k] = call_flag

    u_k = let
      tmp = try
        -K(Kmat, call_flag) * x[k]
      catch err
        # fallback for older generators that expect only Kmat
        -K(Kmat) * x[k]
      end
      isa(tmp, AbstractVector) ? tmp : [tmp]
    end

    if any(ismissing.(u_k))
      u[k] = k == 1 ? zeros(size(u_k)) : u[k-1]
    else
      # enforce hold for cloud channel if miss
      if !call_flag && k > 1 && length(u_k) >= 2
        u_k2 = copy(u_k)
        u_k2[2] = u[k-1][2]
        u[k] = u_k2
      else
        u[k] = u_k
      end
    end

    x[k+1] = sys.A * x[k] + sys.B * u[k]
  end
  return x, u, cloud_calls
end

"""Discretize continuous system and compute LQR K."""
function synthesize(sys::StateSpace{Continuous}, h::Real)
  phi = ℯ^(h * sys.A)
  Gamma = int_expAs_B(sys.A, sys.B, 0, h)
  _sys = ss(phi, Gamma, sys.C, sys.D, h)
  K = lqr(Discrete, _sys.A, _sys.B, I, I)
  return _sys, K
end

"""Discretize with single input delay Dc."""
function synthesize(sys::StateSpace{Continuous}, h::Real, Dc::Real)
  n = floor(Int, Dc / h)
  _Dc = Dc - n * h
  phi = ℯ^(h * sys.A)
  Gamma1 = int_expAs_B(sys.A, sys.B, h - _Dc, h)
  Gamma2 = int_expAs_B(sys.A, sys.B, 0, h - _Dc)
  I_block = let
    tmp = kron(I(n), I(size(phi, 2)))
    size(tmp, 2) != 0 ? tmp : zeros(0, size(phi, 2))
  end
  Z_row = zeros(1, size(phi, 2) * (n + 1) + size(Gamma1, 2))
  Gamma_col1 = [Gamma1; zeros(size(Gamma1, 1) * (n), size(Gamma1, 2))]
  phi_row = [phi zeros(size(phi, 1), size(Z_row, 2) - size(Gamma_col1, 2) - size(phi, 2))]
  Z_col = zeros(size(phi, 1) * (n), size(Z_row, 2) - size(Gamma_col1, 2) - size(I_block, 2))
  phi_aug = vcat(hcat(vcat(phi_row, hcat(I_block, Z_col)), Gamma_col1), Z_row)
  Gamma_aug = [Gamma2; zeros(size(Gamma2, 1) * (n), size(Gamma2, 2)); I]
  C_aug = [sys.C zeros(size(sys.C, 1), size(phi_aug, 2) - size(sys.C, 2))]
  D_aug = [sys.D zeros(size(sys.D, 1), size(Gamma_aug, 2) - size(sys.D, 2))]
  _sys = ss(phi_aug, Gamma_aug, C_aug, D_aug, h)
  K = lqr(Discrete, _sys.A, _sys.B, I, I)
  return _sys, K
end

"""Discretize with two input delays merged by alpha."""
function synthesize(sys::StateSpace{Continuous}, h::Real, Dc1::Real, Dc2::Real, alpha::Real)
  n = floor(Int, Dc2 / h)
  _Dc2 = Dc2 - n * h
  ue_before_uc = (Dc2 - n * h) > Dc1
  phi = ℯ^(h * sys.A)
  if ue_before_uc
    Gamma1 = int_expAs_B(sys.A, sys.B, h - _Dc2, h - _Dc2 + Dc1)
    Gamma2 = int_expAs_B(sys.A, sys.B, 0, _Dc2 - Dc1)
    Gamma3 = int_expAs_B(sys.A, sys.B, 0, h - _Dc2)
    I_block = let
      tmp = kron(I(n), I(size(phi, 2)))
      size(tmp, 2) != 0 ? tmp : zeros(0, size(phi, 2))
    end
    Z_row = zeros(1, size(phi, 2) * (n + 1) + 2 * size(Gamma1, 2))
    Gamma_col1 = [Gamma1; zeros(size(Gamma1, 1) * (n), size(Gamma1, 2))]
    Gamma_col2 = [Gamma1 * (1 - alpha); zeros(size(Gamma1, 1) * (n), size(Gamma1, 2))]
    phi_row = [phi zeros(size(phi, 1), size(Z_row, 2) - size(Gamma_col1, 2) - size(Gamma_col2, 2) - size(phi, 2))]
    Z_col = zeros(size(phi, 1) * (n), size(Z_row, 2) - size(Gamma_col1, 2) - size(Gamma_col2, 2) - size(I_block, 2))
    phi_aug = vcat(hcat(vcat(phi_row, hcat(I_block, Z_col)), Gamma_col1, Gamma_col2), Z_row, Z_row)
    Gamma_aug = [(Gamma3*alpha+Gamma2) (Gamma3*(1-alpha)); zeros(size(Gamma2, 1) * (n), size(Gamma2, 2)) zeros(size(Gamma3, 1) * (n), size(Gamma3, 2)); I zeros(1, size(Gamma3, 2)); zeros(1, size(Gamma2, 2)) I]
    C_aug = [sys.C zeros(size(sys.C, 1), size(phi_aug, 2) - size(sys.C, 2))]
    D_aug = [sys.D zeros(size(sys.D, 1), size(Gamma_aug, 2) - size(sys.D, 2))]
    _sys = ss(phi_aug, Gamma_aug, C_aug, D_aug, h)
  else
    Gamma1 = int_expAs_B(sys.A, sys.B, h - Dc1, h - Dc1 + _Dc2)
    Gamma2 = int_expAs_B(sys.A, sys.B, 0, Dc1 - _Dc2)
    Gamma3 = int_expAs_B(sys.A, sys.B, 0, h - Dc1)
    I_block = let
      tmp = kron(I(n), I(size(phi, 2)))
      size(tmp, 2) != 0 ? tmp : zeros(0, size(phi, 2))
    end
    Z_row = zeros(1, size(phi, 2) * (n + 1) + 2 * size(Gamma1, 2))
    Gamma_col1 = [Gamma1; zeros(size(Gamma1, 1) * (n), size(Gamma1, 2))]
    Gamma_col2 = [Gamma1 * (1 - alpha); zeros(size(Gamma1, 1) * (n), size(Gamma1, 2))]
    phi_row = [phi zeros(size(phi, 1), size(Z_row, 2) - size(Gamma_col1, 2) - size(Gamma_col2, 2) - size(phi, 2))]
    Z_col = zeros(size(phi, 1) * (n), size(Z_row, 2) - size(Gamma_col1, 2) - size(Gamma_col2, 2) - size(I_block, 2))
    phi_aug = vcat(hcat(vcat(phi_row, hcat(I_block, Z_col)), Gamma_col1, Gamma_col2), Z_row, Z_row)
    Gamma_aug = [(Gamma3*alpha) (Gamma3*(1-alpha)+Gamma2); zeros(size(Gamma3, 1) * (n), size(Gamma3, 2)) zeros(size(Gamma2, 1) * (n), size(Gamma2, 2)); I zeros(1, size(Gamma2, 2)); zeros(1, size(Gamma3, 2)) I]
    C_aug = [sys.C zeros(size(sys.C, 1), size(phi_aug, 2) - size(sys.C, 2))]
    D_aug = [sys.D zeros(size(sys.D, 1), size(Gamma_aug, 2) - size(sys.D, 2))]
    _sys = ss(phi_aug, Gamma_aug, C_aug, D_aug, h)
  end
  K = lqr(Discrete, _sys.A, _sys.B, I, I)
  return _sys, K
end