// test/BH/PenningTrapBHManager.hpp
//
// Penning trap — Barnes-Hut backend.
// Same problem as alpine/PenningTrapManager.h (FFT solver) and
// electrostaticPIF/PenningTrapPIF.cpp, i.e. the 3D Penning trap of the NEOPIC
// evaluation (operator_learning, scripts/pic_eval), with the field solve
// routed through ippl::nbody::NBodySolver instead of FFT-PIC.
//
// Physics (q/m = -1, as in Alpine):
//   dv/dt = -(E_self + E_ext + v x B),  B = B0 * z-hat
//   E_self : BH solve (open boundaries)
//   E_ext  : Penning quadrupole, same form as Alpine LeapFrogStep:
//            (-kxy x, -kxy y, +kz z) about the trap centre,
//            kxy = V0 / (2 Lz^2), kz = V0 / Lz^2, V0 = 30 Lz, Lz = box length
//
// Step ordering: borisHalf - drift - BH solve - borisHalf
//   borisHalf advances v by dt/2 (E-kick dt/4, B-rotation over dt/2,
//   E-kick dt/4), so one full step advances v by dt.

#ifndef IPPL_BH_PENNING_TRAP_BH_MANAGER_HPP
#define IPPL_BH_PENNING_TRAP_BH_MANAGER_HPP

#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>

#include <mpi.h>

#include "NBody/NBodyManager.hpp"
#include "NBody/NBodyParticleContainer.hpp"

#include "BHRandom.hpp"

// Do NOT define file-scope Conserved/Dependent aliases here —
// use fields::StdConserved / fields::StdDependent from BHFieldLists.hpp
// (pulled in transitively through NBodyParticleContainer.hpp).

namespace ippl::nbody {

// Energies for the CSV (defined in PenningTrapBHManager.cu/.cpp), global (MPI-reduced):
//   potential : electrostatic self-energy U = 0.5 ∫|E|² dV (open space), via the
//               Coulomb virial  U = Σ_i q_i (r_i - r_q)·E_i,  r_q = charge centroid
//   kinetic   : 0.5 Σ_i |v_i|²   (unit mass per particle, as in Alpine)
struct PenningEnergy {
    double potential;
    double kinetic;
};

template <class P>
PenningEnergy reducePenningEnergy(NBodyParticleContainer<P, 3>& pc);

// Forward declaration of reduceExSumSq (defined in LandauDampingBHManager.cu/.cpp)
template <class P>
typename P::Tc reduceExSumSq(NBodyParticleContainer<P, 3>& pc);

// Forward declaration of applyBorisKick (defined in PenningTrapBHManager.cu/.cpp).
// Advances the owned particles' velocities by one Boris sub-step of length h
// with E = E_self + E_ext.
template <class P>
void applyBorisKick(NBodyParticleContainer<P, 3>& pc,
                    typename P::Tc h,
                    typename P::Tc B0,
                    typename P::Tc qm,
                    typename P::Tc center,
                    typename P::Tc kxy,
                    typename P::Tc kz);

// Device-parallel Penning trap IC sampler.
// Anisotropic Gaussian in position (sigma_x, sigma_y, sigma_z) about (cx, cy, cz),
// truncated to [0, boxLength) per axis by rejection (as the truncated Gaussian of
// the NEOPIC code and IPPL's inverse transform sampling); velocities N(0, sigmaV).
template <class P>
inline void samplePenningIC(NBodyParticleContainer<P, 3>& pc,
                             unsigned localN,
                             unsigned long firstGlobal,
                             typename P::Tc sigma_x,
                             typename P::Tc sigma_y,
                             typename P::Tc sigma_z,
                             typename P::Tc cx,
                             typename P::Tc cy,
                             typename P::Tc cz,
                             typename P::Tc boxLength,
                             typename P::Tc sigmaV,
                             typename P::Th smoothingH,
                             typename P::Tm qPerParticle,
                             unsigned long seed) {
    using Tc = typename P::Tc;
    using Th = typename P::Th;
    using Tm = typename P::Tm;
    if (localN == 0) { return; }

    Tc* Rx = getRaw<"Rx">(pc); Tc* Ry = getRaw<"Ry">(pc); Tc* Rz = getRaw<"Rz">(pc);
    Tc* px = getRaw<"Px">(pc); Tc* py = getRaw<"Py">(pc); Tc* pz = getRaw<"Pz">(pc);
    Tm* q  = getRaw<"charge">(pc);
    Th* h  = getRaw<"h">(pc);

    // Copy all parameters into local const variables so the
    // KOKKOS_LAMBDA can capture them by value in CUDA.
    const uint64_t base    = static_cast<uint64_t>(seed)
                           + static_cast<uint64_t>(firstGlobal);
    const Tc lSigmaX       = sigma_x;
    const Tc lSigmaY       = sigma_y;
    const Tc lSigmaZ       = sigma_z;
    const Tc lCx           = cx;
    const Tc lCy           = cy;
    const Tc lCz           = cz;
    const Tc lBox          = boxLength;
    const Tc lSigmaV       = sigmaV;
    const Th lSmoothingH   = smoothingH;
    const Tm lQPerParticle = qPerParticle;

    Kokkos::parallel_for(
        "samplePenningIC", static_cast<long>(localN),
        KOKKOS_LAMBDA(const long t) {
            uint64_t s = base + static_cast<uint64_t>(t);
            Tc x, y, z;
            do { x = lCx + lSigmaX * bhNormal<Tc>(s); } while (x < Tc(0) || x >= lBox);
            do { y = lCy + lSigmaY * bhNormal<Tc>(s); } while (y < Tc(0) || y >= lBox);
            do { z = lCz + lSigmaZ * bhNormal<Tc>(s); } while (z < Tc(0) || z >= lBox);
            Rx[t] = x;
            Ry[t] = y;
            Rz[t] = z;
            px[t] = lSigmaV * bhNormal<Tc>(s);
            py[t] = lSigmaV * bhNormal<Tc>(s);
            pz[t] = lSigmaV * bhNormal<Tc>(s);
            q[t]  = lQPerParticle;
            h[t]  = lSmoothingH;
        });
    Kokkos::fence();
}

template <class P, unsigned Dim>
class PenningTrapBHManager : public NBodyManager<P, Dim> {
    static_assert(Dim == 3, "PenningTrapBHManager requires Dim == 3");

    using Base = NBodyManager<P, Dim>;
    using typename Base::Container;
    using typename Base::Solver;
    using typename Base::SolverParams;
    using Tc = typename P::Tc;
    using Th = typename P::Th;
    using Tm = typename P::Tm;

public:
    struct Config {
        unsigned long N          = 1000000;
        int           Nt         = 300;
        float         theta      = 0.5f;
        unsigned long seed       = 42;
        int           numShells  = 1;
        Th            smoothH    = Th(0.1);   // softening ~ mean interparticle spacing
        bool          leafBasedH = true;
        // Penning trap physical parameters (normalised units), NEOPIC Penning case
        Tc            B0         = Tc(5.0);      // axial magnetic field
        Tc            boxLength  = Tc(25.0);     // periodic box [0, L]^3
        Tc            totalQ     = Tc(-1562.5);  // total charge of the bunch
        Tc            sigmaX     = Tc(3.0);      // bunch widths
        Tc            sigmaY     = Tc(1.0);
        Tc            sigmaZ     = Tc(4.0);
        Tc            sigmaV     = Tc(1.0);      // thermal velocity
    };

    explicit PenningTrapBHManager(Config cfg)
        : Base(cfg.N, cfg.Nt,
               /*dt=*/Tc(0.05)) // * (cfg.rmax / Tc(2048)))  // dt = 0.5 * dx_finest
        , cfg_m(cfg)
        , L_m(cfg.boxLength) {}

protected:

    void prepareSolverInputs(bool collect) override {
        auto& pc = this->pc();
        {
            static auto t = IpplTimings::getTimer("bh.syncGrav");
            ippl::nbody::GpuTimer scope(t, collect);
            // Use the namespaced aliases from BHFieldLists.hpp —
            // do NOT use file-scope Conserved/Dependent.
            syncGravBH<P, fields::StdConserved, fields::StdDependent>(pc);
        }
        {
            static auto t = IpplTimings::getTimer("bh.haloCharge");
            ippl::nbody::GpuTimer scope(t, collect);
            pc.exchangeHalos(std::tie(pc.template getDV<"charge">()),
                             pc.haloSendBuf(), pc.haloRecvBuf());
        }
    }

    void initializeContainer() override {
        using cstone::BoundaryType;
        const unsigned bucketSizeFocus = 64u;
        const unsigned bucketSize = std::max<unsigned>(
            bucketSizeFocus,
            static_cast<unsigned>(cfg_m.N / (100ul * this->numRanks())));
        // Periodic box, as the PIC/PIF references (Ewald needs a cubic box)
        auto pc = std::make_unique<Container>(
            this->rank(), this->numRanks(),
            bucketSize, bucketSizeFocus, cfg_m.theta,
            std::array<Tc, 6>{Tc(0), L_m, Tc(0), L_m, Tc(0), L_m},
            std::array<BoundaryType, 3>{
                BoundaryType::periodic, BoundaryType::periodic, BoundaryType::periodic});
        this->setContainer(std::move(pc));
    }

    void initializeParticles() override {
        // Truncated Gaussian bunch centred in the box, as Alpine/PIF and NEOPIC
        const Tc c            = center_m();
        const Tm qPerParticle = static_cast<Tm>(cfg_m.totalQ / static_cast<Tc>(this->N()));

        samplePenningIC<P>(this->pc(),
                           static_cast<unsigned>(this->localN()),
                           this->firstGlobal(),
                           cfg_m.sigmaX, cfg_m.sigmaY, cfg_m.sigmaZ, c, c, c,
                           L_m, cfg_m.sigmaV,
                           cfg_m.smoothH, qPerParticle,
                           cfg_m.seed);
        this->pc().setUniformH(cfg_m.smoothH);
        this->pc().setLeafBasedH(cfg_m.leafBasedH);
    }

    void initializeSolverParams(SolverParams& p) override {
        // Electrostatic Coulomb (q/m = -1, plasma units)
        p.G                              = -Tc(1) / (Tc(4) * Tc(M_PI));
        p.theta                          = cfg_m.theta;
        p.numShells                      = cfg_m.numShells;
        p.ewaldSettings.numReplicaShells = cfg_m.numShells;
    }

    void post_initial_solve() override {
        openCsvHeader();
#ifdef IPPL_ENABLE_OPENPMD
        this->openOpenPMD("PenningTrapBH_" + std::to_string(this->N()) + ".h5");
#endif
    }

    void advanceImpl() override {
        // Boris leapfrog: half-step Boris, drift, BH solve, half-step Boris
        borisKickHalf();
        this->drift();
        this->solve();
        borisKickHalf();
    }

    void dumpImpl() override {
        // Collective reductions: every rank must call them before the rank-0 guard.
        const PenningEnergy e = reducePenningEnergy<P>(this->pc());

        // Particle-sampled MC estimator of ∫ Ex² dV (same as LandauDampingBH).
        // Only meaningful for near-uniform densities; kept for continuity.
        const Tc sumSq       = reduceExSumSq<P>(this->pc());
        const Tc fieldEnergy = (volume_m() / static_cast<Tc>(this->N())) * sumSq;

        if (this->rank() != 0) { return; }
        std::ofstream row(csvPath_m, std::ios::app);
        row.precision(10);
        row.setf(std::ios::scientific, std::ios::floatfield);
        row << this->time()            << " "
            << e.potential             << " "
            << e.kinetic               << " "
            << e.potential + e.kinetic << " "
            << fieldEnergy             << "\n";
    }

private:
    void borisKickHalf() {
        static IpplTimings::TimerRef t = IpplTimings::getTimer("borisKick");
        ScopedIpplTimer scope(t);
        // Half step: h = dt/2. q/m = -1 for electrons in plasma units.
        // External trap field with Alpine's form, scaled to this box.
        const Tc length = Tc(2) * L_m;
        const Tc V0     = Tc(30) * length;
        applyBorisKick<P>(this->pc(),
                          Tc(0.5) * static_cast<Tc>(this->dt()),
                          cfg_m.B0,
                          /*qm=*/Tc(-1),
                          /*center=*/Tc(0),
                          /*kxy=*/V0 / (Tc(2) * length * length),
                          /*kz=*/V0 / (length * length));
    }

    // External quadrupole (Alpine's form): V0 = 30 L, about the box centre
    Tc center_m() const { return Tc(0.5) * L_m; }
    Tc kxy_m() const { return Tc(30) * L_m / (Tc(2) * L_m * L_m); }
    Tc kz_m() const { return Tc(30) * L_m / (L_m * L_m); }

    void openCsvHeader() {
        std::ostringstream oss;
        oss << "data/FieldPenningBH_" << this->N() << ".csv";
        csvPath_m = oss.str();
        if (this->rank() != 0) { return; }
        std::ofstream header(csvPath_m, std::ios::out);
        // Same column names/format as Alpine's ParticleField CSV where they exist
        // (comma-separated header, space-separated rows).
        header << "time, Potential_energy, Kinetic_energy, Total_energy, Ex_field_energy\n";
    }

    Tc volume_m() const { return L_m * L_m * L_m; }

    Config      cfg_m;
    const Tc    L_m;  // periodic box length
    std::string csvPath_m;
};

}  // namespace ippl::nbody

#endif  // IPPL_BH_PENNING_TRAP_BH_MANAGER_HPP