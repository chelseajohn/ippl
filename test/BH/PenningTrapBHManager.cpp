// test/BH/PenningTrapBHManager.cpp  — CPU/OpenMP backend
// Same body as the .cu file; Kokkos::parallel_for dispatches to OpenMP.

#include "NBody/NBodyParticleContainer.hpp"
#include "PenningTrapBHManager.hpp"

#include <mpi.h>

namespace ippl::nbody {

template <class P>
void applyBorisKick(NBodyParticleContainer<P, 3>& pc,
                    typename P::Tc h,
                    typename P::Tc B0,
                    typename P::Tc qm,
                    typename P::Tc center,
                    typename P::Tc kxy,
                    typename P::Tc kz) {
    using Tc = typename P::Tc;
    using Ta = typename P::Ta;

    // Owned particles only: [startIndex, endIndex). Halos live outside this
    // range (same convention as leapfrogKickHalf / leapfrogDrift).
    const long start = static_cast<long>(pc.startIndex());
    const long end   = static_cast<long>(pc.endIndex());
    if (end <= start) { return; }

    const Ta* Ex = getRaw<"Ex">(pc); const Ta* Ey = getRaw<"Ey">(pc); const Ta* Ez = getRaw<"Ez">(pc);
    const Tc* Rx = getRaw<"Rx">(pc); const Tc* Ry = getRaw<"Ry">(pc); const Tc* Rz = getRaw<"Rz">(pc);
    Tc* px = getRaw<"Px">(pc); Tc* py = getRaw<"Py">(pc); Tc* pz = getRaw<"Pz">(pc);

    // Boris algorithm over a sub-step h:
    //   E       = E_self + E_ext(x)
    //   v_minus = v + (h/2) * qm * E
    //   t       = qm * B * (h/2)   (B = B0 z-hat => t = {0, 0, tz})
    //   s       = 2*t / (1 + |t|^2)
    //   v_prime = v_minus + v_minus x t
    //   v_plus  = v_minus + v_prime x s
    //   v_new   = v_plus + (h/2) * qm * E
    const Tc hh = Tc(0.5) * h;
    const Tc tz = qm * B0 * hh;
    const Tc s  = Tc(2) * tz / (Tc(1) + tz * tz);

    Kokkos::parallel_for(
        "borisKick", Kokkos::RangePolicy<>(start, end),
        KOKKOS_LAMBDA(const long i) {
            // self field + Penning quadrupole (same form as Alpine)
            const Tc ex = static_cast<Tc>(Ex[i]) - kxy * (Rx[i] - center);
            const Tc ey = static_cast<Tc>(Ey[i]) - kxy * (Ry[i] - center);
            const Tc ez = static_cast<Tc>(Ez[i]) + kz  * (Rz[i] - center);

            // half E-kick
            Tc vx = px[i] + hh * qm * ex;
            Tc vy = py[i] + hh * qm * ey;
            Tc vz = pz[i] + hh * qm * ez;

            // Boris rotation (B = B0 z-hat); vz unchanged
            const Tc vx_prime = vx + vy * tz;
            const Tc vy_prime = vy - vx * tz;
            vx = vx + vy_prime * s;
            vy = vy - vx_prime * s;

            // half E-kick again
            px[i] = vx + hh * qm * ex;
            py[i] = vy + hh * qm * ey;
            pz[i] = vz + hh * qm * ez;
        });
    Kokkos::fence();
}

namespace {
// Array reduction (doubles), 10 sums over owned particles:
//   0: Σ q r·E      1-3: Σ q E      4-6: Σ q r      7: Σ q      8: Σ |v|²   9: unused
template <class Tc, class Ta, class Tm>
struct PenningEnergyFunctor {
    using value_type = double[];
    static constexpr unsigned value_count = 10;

    const Tc *Rx, *Ry, *Rz, *px, *py, *pz;
    const Ta *Ex, *Ey, *Ez;
    const Tm *q;

    KOKKOS_INLINE_FUNCTION void operator()(const long i, value_type a) const {
        const double qi = q[i];
        const double x = Rx[i], y = Ry[i], z = Rz[i];
        const double ex = Ex[i], ey = Ey[i], ez = Ez[i];
        a[0] += qi * (x * ex + y * ey + z * ez);
        a[1] += qi * ex;  a[2] += qi * ey;  a[3] += qi * ez;
        a[4] += qi * x;   a[5] += qi * y;   a[6] += qi * z;
        a[7] += qi;
        a[8] += double(px[i]) * px[i] + double(py[i]) * py[i] + double(pz[i]) * pz[i];
    }
    KOKKOS_INLINE_FUNCTION void join(value_type d, const value_type s) const {
        for (unsigned k = 0; k < value_count; ++k) { d[k] += s[k]; }
    }
    KOKKOS_INLINE_FUNCTION void init(value_type d) const {
        for (unsigned k = 0; k < value_count; ++k) { d[k] = 0.0; }
    }
};
}  // namespace

// Electrostatic energy via the Coulomb virial. For pairwise 1/r forces
//   Σ_i r_i·F_i = Σ_{i<j} q_i q_j / (4π r_ij) = U,
// independent of the origin when Σ F_i = 0. Evaluated about the charge
// centroid r_q to suppress the small net force left by the BH multipole
// approximation:  U = Σ q r·E - r_q · Σ q E.
// U equals 0.5 ∫|E|² dV in open space (the quantity Alpine's Potential_energy
// approximates on its grid). Softening (h) makes it approximate at O(h²/r²).
template <class P>
PenningEnergy reducePenningEnergy(NBodyParticleContainer<P, 3>& pc) {
    using Tc = typename P::Tc;
    using Ta = typename P::Ta;
    using Tm = typename P::Tm;

    const long start = static_cast<long>(pc.startIndex());
    const long end   = static_cast<long>(pc.endIndex());

    double local[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (end > start) {
        PenningEnergyFunctor<Tc, Ta, Tm> f{
            getRaw<"Rx">(pc), getRaw<"Ry">(pc), getRaw<"Rz">(pc),
            getRaw<"Px">(pc), getRaw<"Py">(pc), getRaw<"Pz">(pc),
            getRaw<"Ex">(pc), getRaw<"Ey">(pc), getRaw<"Ez">(pc),
            getRaw<"charge">(pc)};
        Kokkos::parallel_reduce("penningEnergy", Kokkos::RangePolicy<>(start, end), f, local);
        Kokkos::fence();
    }
    double g[10];
    MPI_Allreduce(local, g, 10, MPI_DOUBLE, MPI_SUM, pc.comm());

    const double Q = g[7];
    double U = g[0];
    if (Q != 0.0) {
        for (int d = 0; d < 3; ++d) { U -= (g[4 + d] / Q) * g[1 + d]; }
    }
    return PenningEnergy{U, 0.5 * g[8]};
}

#define INSTANTIATE_BORIS(POLICY, T)                                        \
    template void applyBorisKick<POLICY>(NBodyParticleContainer<POLICY, 3>&, \
                                         T, T, T, T, T, T);                    \
    template PenningEnergy reducePenningEnergy<POLICY>(NBodyParticleContainer<POLICY, 3>&);

INSTANTIATE_BORIS(DoublePrecision, double)
INSTANTIATE_BORIS(MixedPrecision,  double)
INSTANTIATE_BORIS(FloatPrecision,  float)

#undef INSTANTIATE_BORIS

}  // namespace ippl::nbody