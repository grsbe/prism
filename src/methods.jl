# Method configurations: plain settings, turned into a solver by `init`.

"""Configuration for reusable FISTA. The initialized solver owns its workspace."""
struct FISTA{S,T,U}
    step::S
    stop::U
    power_iterations::Int
    power_safety::T
end

function FISTA(; step=:auto, stop=DualGapStop(), power_iterations=50,
                power_safety=1.2)
    stop isa Union{KKTStop,GradientMappingStop,DualGapStop} ||
        throw(ArgumentError("FISTA stop must be KKTStop, GradientMappingStop, or DualGapStop"))
    return FISTA(step, stop, power_iterations, power_safety)
end

"""Configuration for reusable CPU ADMM with a fixed factorization parameter."""
struct ADMM{T,S<:Union{DualGapStop,KKTStop}}
    rho::T
    stop::S
    feasibility_atol::T
    feasibility_rtol::T
end

function ADMM(; rho=1.0, stop=DualGapStop(), feasibility_atol=1e-8,
              feasibility_rtol=1e-4)
    stop isa Union{DualGapStop,KKTStop} ||
        throw(ArgumentError("ADMM stop must be DualGapStop or KKTStop"))
    T = float(promote_type(typeof(rho), typeof(feasibility_atol),
                           typeof(feasibility_rtol)))
    return ADMM(T(rho), stop, T(feasibility_atol), T(feasibility_rtol))
end

"""Optional Gurobi QP backend; requires Gurobi.jl and JuMP.jl."""
struct GurobiBackend
    verbose::Bool
    time_limit::Union{Nothing,Float64}
end

function GurobiBackend(; verbose=false, time_limit=nothing)
    if !isnothing(time_limit)
        time_limit isa Real && isfinite(time_limit) && time_limit > 0 ||
            throw(ArgumentError("time_limit must be positive and finite"))
    end
    return GurobiBackend(verbose, isnothing(time_limit) ? nothing :
                         Float64(time_limit))
end
