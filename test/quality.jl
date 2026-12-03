using Aqua
using JET

@testset "package quality (Aqua)" begin
    Aqua.test_all(Prism)
end

@testset "static analysis (JET)" begin
    JET.test_package(Prism; target_modules=(Prism,))
end
