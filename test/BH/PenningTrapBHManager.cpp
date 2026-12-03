// test/BH/PenningTrapBHManager.cpp  — CPU/OpenMP backend
// Same body as the .cu file; Kokkos::parallel_for dispatches to OpenMP.

#include "NBody/NBodyParticleContainer.hpp"
#include "PenningTrapBHManager.hpp"

#include <mpi.h>

#include <cmath>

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
// Array reduction (doubles) over owned particles:
//   0: Σ m |v|²   1: Σ q phi_ext   2-4: Σ m v      (m = -q for q/m = -1)
template <class Tc, class Tm>
struct PenningDiagFunctor {
    using value_type = double[];
    static constexpr unsigned value_count = 5;

    const Tc *Rx, *Ry, *Rz, *px, *py, *pz;
    const Tm *q;
    double center, halfKxy, halfKz;

    KOKKOS_INLINE_FUNCTION void operator()(const long i, value_type a) const {
        const double qi = q[i];
        const double m  = -qi;
        const double vx = px[i], vy = py[i], vz = pz[i];
        const double dx = Rx[i] - center, dy = Ry[i] - center, dz = Rz[i] - center;
        a[0] += m * (vx * vx + vy * vy + vz * vz);
        a[1] += qi * (halfKxy * (dx * dx + dy * dy) - halfKz * dz * dz);
        a[2] += m * vx;
        a[3] += m * vy;
        a[4] += m * vz;
    }
    KOKKOS_INLINE_FUNCTION void join(value_type d, const value_type s) const {
        for (unsigned k = 0; k < value_count; ++k) { d[k] += s[k]; }
    }
    KOKKOS_INLINE_FUNCTION void init(value_type d) const {
        for (unsigned k = 0; k < value_count; ++k) { d[k] = 0.0; }
    }
};
}  // namespace

// Kinetic energy, energy in the external quadrupole and momentum of the owned
// particles, MPI-reduced. phi_ext = kxy/2 [(x-c)² + (y-c)²] - kz/2 (z-c)² is the
// potential of the external field (-kxy x, -kxy y, +kz z) used in applyBorisKick.
template <class P>
PenningEnergy reducePenningEnergy(NBodyParticleContainer<P, 3>& pc,
                                  typename P::Tc center,
                                  typename P::Tc kxy,
                                  typename P::Tc kz) {
    using Tc = typename P::Tc;
    using Tm = typename P::Tm;

    const long start = static_cast<long>(pc.startIndex());
    const long end   = static_cast<long>(pc.endIndex());

    double local[5] = {0, 0, 0, 0, 0};
    if (end > start) {
        PenningDiagFunctor<Tc, Tm> f{
            getRaw<"Rx">(pc), getRaw<"Ry">(pc), getRaw<"Rz">(pc),
            getRaw<"Px">(pc), getRaw<"Py">(pc), getRaw<"Pz">(pc),
            getRaw<"charge">(pc),
            static_cast<double>(center), 0.5 * static_cast<double>(kxy),
            0.5 * static_cast<double>(kz)};
        Kokkos::parallel_reduce("penningDiagnostics", Kokkos::RangePolicy<>(start, end), f,
                                local);
        Kokkos::fence();
    }
    double g[5];
    MPI_Allreduce(local, g, 5, MPI_DOUBLE, MPI_SUM, pc.comm());

    return PenningEnergy{0.5 * g[0], g[1], std::sqrt(g[2] * g[2] + g[3] * g[3] + g[4] * g[4])};
}

#define INSTANTIATE_BORIS(POLICY, T)                                        \
    template void applyBorisKick<POLICY>(NBodyParticleContainer<POLICY, 3>&, \
                                         T, T, T, T, T, T);                    \
    template PenningEnergy reducePenningEnergy<POLICY>(NBodyParticleContainer<POLICY, 3>&, \
                                                       T, T, T);

INSTANTIATE_BORIS(DoublePrecision, double)
INSTANTIATE_BORIS(MixedPrecision,  double)
INSTANTIATE_BORIS(FloatPrecision,  float)

#undef INSTANTIATE_BORIS

}  // namespace ippl::nbody