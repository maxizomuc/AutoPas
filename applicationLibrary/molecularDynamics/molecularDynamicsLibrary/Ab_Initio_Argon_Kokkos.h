/*
 * @file Ab_initio_Argon_Kokkos inspired by LJFunctorKokkos
 * @date 27.10.26
 * @author Maximilian Zoller
 */

#pragma once

#ifdef AUTOPAS_ENABLE_KOKKOS

#include "autopas/utils/ArrayMath.h"
#include "autopas/baseFunctors/KokkosFunctor.h"
#include "autopas/baseFunctors/PairwiseFunctor.h"
#include "yaml-cpp/emittermanip.h"

namespace mdLib
{
    template <class Particle_T, bool applyShift = false, bool useMixing = false,
              autopas::FunctorN3Modes useNewton3 = autopas::FunctorN3Modes::Both, bool calculateGlobals = false,
              bool countFLOPs = false, bool relevantForTuning = true>

    class Ab_Initio_Argon_Kokkos : public autopas::PairwiseFunctor<
                                       Particle_T, Ab_Initio_Argon_Kokkos<
                                           Particle_T, applyShift, useMixing, useNewton3, calculateGlobals, countFLOPs,
                                           relevantForTuning>>,
                                   public autopas::KokkosFunctor
    {
    public:

        /**
       * Structure of the SoAs defined by the particle
       */
        using SoAArraysType = typename Particle_T::SoAArraysType;

        /**
         * Precision of SoA entries
         */
        using FloatPrecision = typename Particle_T::ParticleSoAFloatPrecision;

        explicit Ab_Initio_Argon_Kokkos(double cutoff) : autopas::PairwiseFunctor<
                                                             Particle_T, Ab_Initio_Argon_Kokkos>(cutoff),
                                                         KokkosFunctor(),
                                                         _cutoffSquared{static_cast<FloatPrecision>(cutoff * cutoff)}
        {}

        void AoSFunctor(Particle_T &i, Particle_T &j, bool newton3) final
        {
            //TODO fix calculation mistakes
            using namespace autopas::utils::ArrayMath::literals;
            if (i.isDummy() or j.isDummy()) {
                return;
            }
            const FloatPrecision sigmaSquared = 1.;  // TODO: extract that somehow somewhere else
            const FloatPrecision epsilon24 = 24.;    // TODO: extract that somehow somewhere else

            const auto dr = i.getR() - j.getR();
            const double dr2 = autopas::utils::ArrayMath::dot(dr, dr);

            if (dr2 > _cutoffSquared) {
                return;
            }

            const FloatPrecision r = sqrt(dr2);
            const FloatPrecision br = b * r;
            const FloatPrecision e_br = exp(-br);
            const FloatPrecision inv_dr = 1. / r;
            const FloatPrecision inv_dr2 = 1. / dr2;

            FloatPrecision outerSum = 0.;
            FloatPrecision innerSum = 0.;

            for (int n = 3; n <= 8; n++)
            {
                for (int k = 0 ; k <= 2 * n ; k++)
                {
                    innerSum +=  (pow(br, k)/Fak[k]);
                    innerSum +=  (br * (pow(br, 2 * n)/Fak[(2 * n)]));
                }
                outerSum +=  ((C_2n[n-3])/(pow(r, ((2 * n) + 2)))) * (2 * n - (e_br * (2 * n * innerSum)));

                innerSum = 0.;
            }

            //reusing inner sum for final calculations with A*exp()
            const double  Aexpa = A * exp( ((a1 * r) + (a2 * dr2) + (a_1 * inv_dr) + (a_2 * inv_dr2)) );
            innerSum = Aexpa * ((a1 * inv_dr) + (2 * a2) - (a_1 * inv_dr2 * inv_dr) - (2 * a_2 * inv_dr2 * inv_dr2));
            const double fac =  (innerSum - outerSum);
            auto f = dr * fac;
            i.addF(f);
            if (newton3)
            {
                //only for newton 3
                j.subF(f);
            }


        }

        constexpr static bool globalCalculationRequested() { return calculateGlobals; }

        double getPotentialEnergy() const { return _potentialEnergy; }

        double getVirial() const { return _virial; }

        void SoAFunctorSingle(autopas::SoAView<SoAArraysType> soa, bool newton3) final {
            // No Op, TODO: make sure this is never used (also not in remainder traversal)

            if (soa.size() == 0) {
                return;
            }

            std::cout << "Trying to call non-existing function LJFunctorKokkos::SoAFunctorSingle" << std::endl;
        }

        void SoAFunctorPair(autopas::SoAView<SoAArraysType> soa1, autopas::SoAView<SoAArraysType> soa2, bool newton3) final {
            // No Op, TODO: make sure this is never used (also not in remainder traversal)

            if (soa1.size() == 0 or soa2.size() == 0) {
                return;
            }

            std::cout << "Trying to call non-existing function LJFunctorKokkos::SoAFunctorPair" << std::endl;
        }

        KOKKOS_INLINE_FUNCTION
        void ForceKernelKokkos(const FloatPrecision &x1, const FloatPrecision &y1, const FloatPrecision &z1,
                               const autopas::utilsKokkos::KokkosStorage<Particle_T> &storage2, FloatPrecision &fxAcc,
                               FloatPrecision &fyAcc, FloatPrecision &fzAcc, FloatPrecision &virialSum,
                               FloatPrecision &uPotSum, FloatPrecision cutoffSquared, int i, int j) final {
            const auto owned2 = storage2.template operator()<Particle_T::AttributeNames::ownershipState, false>(j);

            // TODO: compared to the floating point ifs, this takes much more time to execute (consider having ownershipState as float with guaranteed to be exact values)
            if (owned2 != autopas::OwnershipStateFast::dummy) {
                const auto x2 = storage2.template operator()<Particle_T::AttributeNames::posX, false>(j);
                const auto y2 = storage2.template operator()<Particle_T::AttributeNames::posY, false>(j);
                const auto z2 = storage2.template operator()<Particle_T::AttributeNames::posZ, false>(j);

                const FloatPrecision drX = x1 - x2;
                const FloatPrecision drY = y1 - y2;
                const FloatPrecision drZ = z1 - z2;

                const FloatPrecision r = Kokkos::hypot(drX, drY, drZ);

                if ((r * r) <= cutoffSquared && r > 0.) {
                    FloatPrecision fac = 0.;
                    FloatPrecision uPot = 0.;
                    ab_in_arg_pair(r, fac, uPot);

                    fxAcc += fac * drX;
                    fyAcc += fac * drY;
                    fzAcc += fac * drZ;

                    if constexpr (calculateGlobals) {
                        virialSum += fac * drX * drX + fac * drY * drY + fac * drZ * drZ;
                        uPotSum += uPot;
                    }
                }

            } // if owned2 is dummy
        }

        constexpr static auto getNeededAttr() {
            return std::array<typename Particle_T::AttributeNames, 9>{
                Particle_T::AttributeNames::id,
                Particle_T::AttributeNames::posX,
                Particle_T::AttributeNames::posY,
                Particle_T::AttributeNames::posZ,
                Particle_T::AttributeNames::forceX,
                Particle_T::AttributeNames::forceY,
                Particle_T::AttributeNames::forceZ,
                Particle_T::AttributeNames::typeId,
                Particle_T::AttributeNames::ownershipState,
            };
        }

        constexpr static auto getNeededAttr(std::false_type) {
            return std::array<typename Particle_T::AttributeNames, 6>{
                Particle_T::AttributeNames::id,     Particle_T::AttributeNames::posX,
                Particle_T::AttributeNames::posY,   Particle_T::AttributeNames::posZ,
                Particle_T::AttributeNames::typeId, Particle_T::AttributeNames::ownershipState};
        }

        constexpr static auto getComputedAttr() {
            return std::array<typename Particle_T::AttributeNames, 3>{
                Particle_T::AttributeNames::forceX, Particle_T::AttributeNames::forceY, Particle_T::AttributeNames::forceZ};
        }

        /* Interface required stuff */
        std::string getName() final { return "LJFunctorKokkos"; }

        bool isRelevantForTuning() final { return true; }

        bool allowsNewton3() final {
            // TODO: allow also Newton3 (will require changes in other parts of the program)
            return false;
        }

        bool allowsNonNewton3() final {
            // TODO
            return true;
        }

    private:
        FloatPrecision _cutoffSquared;

        static constexpr FloatPrecision A = 46133014.6f;
        static constexpr FloatPrecision b = 40.2517211f;
        static constexpr FloatPrecision a1 = - 29.8337630f;
        static constexpr FloatPrecision a2 = - 9.71208881f;
        static constexpr FloatPrecision a_1 = 0.0275206827f;
        static constexpr FloatPrecision a_2 = - 0.0101489050f;
        //C_6 - C_16
        static constexpr Kokkos::Array<FloatPrecision, 6> C_2n = {
            0.442812017f,
            0.0326707684f,
            0.00245656537f,
            0.000188246247f,
            0.0000147012192f,
            0.00000117006343f
        };
        static constexpr Kokkos::Array<FloatPrecision, 17> Fak = {
            1.f, //0!
            1.f, //1!
            1.f / (2.f), //2!
            1.f / (6.f), //3!
            1.f / (24.f), //4!
            1.f / (120.f), //5!
            1.f / (720.f), //6!
            1.f / (5040.f), //7!
            1.f / (40320.f), //8!
            1.f / (362880.f), //9!
            1.f / (3628800.f), //10!
            1.f / (39916800.f), //11!
            1.f / (479001600.f), //12!
            1.f / (6227020800.f), //13!
            1.f / (87178291200.f), //14!
            1.f / (1307674368000.f), //15!
            1.f / (20922789888000.f), //16!
        };

        static constexpr FloatPrecision inv3 = 1.f / 3.f;
        static constexpr FloatPrecision inv6 = 1.f / 6.f;
        static constexpr FloatPrecision inv7 = 1.f / 7.f;
        static constexpr FloatPrecision inv9 = 1.f / 9.f;
        static constexpr FloatPrecision inv11 = 1.f / 11.f;
        static constexpr FloatPrecision inv12 = 1.f / 12.f;
        static constexpr FloatPrecision inv13 = 1.f / 13.f;
        static constexpr FloatPrecision inv14 = 1.f / 14.f;
        static constexpr FloatPrecision inv15 = 1.f / 15.f;
        static constexpr FloatPrecision inv16 = 1.f / 16.f;




        KOKKOS_INLINE_FUNCTION
        void ab_in_arg_pair(FloatPrecision r, FloatPrecision &fac, FloatPrecision &uPot)
        {
            const FloatPrecision dr2 = r * r;
            const FloatPrecision inv_dr = Kokkos::rcp(r);
            const FloatPrecision inv_dr2 = inv_dr * inv_dr;
            FloatPrecision outerSum = 0.f;
            const FloatPrecision br = b * r;
            FloatPrecision innerSum = 1.f;
            FloatPrecision brbrpow2nplus1 = br * (br * br * br * br * br * br);

            FloatPrecision brkdivkfak = 1.f;
            FloatPrecision r2nplus2 = r * r * r * r * r * r * r * r;

            FloatPrecision test = 0.f;
            const FloatPrecision e_br = Kokkos::exp(-br);

            brkdivkfak *= br * 1.f;
            innerSum +=  brkdivkfak;
            brkdivkfak *= br * 0.5f;
            innerSum +=  brkdivkfak;
            brkdivkfak *= br * inv3;
            innerSum +=  brkdivkfak;
            brkdivkfak *= br * 0.25f;
            innerSum +=  brkdivkfak;
            brkdivkfak *= br * 0.2f;
            innerSum +=  brkdivkfak;
            brkdivkfak *= br * inv6;
            innerSum +=  brkdivkfak;

            FloatPrecision n2 = 6.f;

            test = brbrpow2nplus1 * Fak[6];
            test = test + n2 * innerSum;
            test = n2 - test * e_br;
            test *= (C_2n[0]);
            test *= Kokkos::rcp(r2nplus2);

            outerSum += test;

            //outer 4 and inner 7 - 8
            r2nplus2 *= r * r;
            brbrpow2nplus1 *= br * br;
            brkdivkfak *= br * inv7;
            innerSum +=  brkdivkfak;

            brkdivkfak *= br * 0.125f;
            innerSum +=  brkdivkfak;

            n2 = 8.f;

            test = brbrpow2nplus1 * Fak[8];
            test = test + n2 * innerSum;
            test = n2 - test * e_br;
            test *= (C_2n[1]);
            test *= Kokkos::rcp(r2nplus2);

            outerSum += test;

            //outer 5 and inner 9 - 10
            r2nplus2 *= r * r;
            brbrpow2nplus1 *= br * br;
            brkdivkfak *= br * inv9;
            innerSum +=  brkdivkfak;

            brkdivkfak *= br * 0.1f;
            innerSum +=  brkdivkfak;

            n2 = 10.f;

            test = brbrpow2nplus1 * Fak[10];
            test = test + n2 * innerSum;
            test = n2 - test * e_br;
            test *= (C_2n[2]);
            test *= Kokkos::rcp(r2nplus2);

            outerSum += test;

            //outer 6 and inner 11 - 12
            r2nplus2 *= r * r;
            brbrpow2nplus1 *= br * br;
            brkdivkfak *= br * inv11;
            innerSum +=  brkdivkfak;

            brkdivkfak *= br * inv12;
            innerSum +=  brkdivkfak;

            n2 = 12.f;

            test = brbrpow2nplus1 * Fak[12];
            test = test + n2 * innerSum;
            test = n2 - test * e_br;
            test *= (C_2n[3]);
            test *= Kokkos::rcp(r2nplus2);

            outerSum += test;

            //outer 7 and inner 13 - 14
            r2nplus2 *= r * r;
            brbrpow2nplus1 *= br * br;
            brkdivkfak *= br * inv13;
            innerSum +=  brkdivkfak;

            brkdivkfak *= br * inv14;
            innerSum +=  brkdivkfak;

            n2 = 14.f;

            test = brbrpow2nplus1 * Fak[14];
            test = test + n2 * innerSum;
            test = n2 - test * e_br;
            test *= (C_2n[4]);
            test *= Kokkos::rcp(r2nplus2);

            outerSum += test;

            //outer 8 and inner 15 - 16
            r2nplus2 *= r * r;
            brbrpow2nplus1 *= br * br;
            brkdivkfak *= br * inv15;
            innerSum +=  brkdivkfak;

            brkdivkfak *= br * inv16;
            innerSum +=  brkdivkfak;

            n2 = 16.f;

            test = brbrpow2nplus1 * Fak[16];
            test = test + n2 * innerSum;
            test = n2 - test * e_br;
            test *= (C_2n[5]);
            test *= Kokkos::rcp(r2nplus2);

            outerSum += test;

            //reusing inner sum for final calculations with A*exp()
            const FloatPrecision Aexpa = A * Kokkos::exp( ((a1 * r) + (a2 * dr2) + (a_1 * inv_dr) + (a_2 * inv_dr2)) );
            innerSum = Aexpa * ((a1 * inv_dr) + (2 * a2) - (a_1 * inv_dr2 * inv_dr) - (2 * a_2 * inv_dr2 * inv_dr2));
            fac =  - (innerSum + outerSum);
            if constexpr (calculateGlobals)
            {
                innerSum = 0.f;
                for (int k = 0 ; k <= 6 ; k++)
                {
                    innerSum +=  (Kokkos::pow(br, k)/Fak[k]);
                }
                outerSum = ((C_2n[0])/(Kokkos::pow(r, (6)))) * (1 - (e_br * innerSum)) ;
                //calculate u(r)
                for (int n = 4; n <= 8; n++)
                {
                    for (int k = ((2 * (n - 1)) + 1 ); k <= 2 * n ; k++)
                    {
                        innerSum +=  (Kokkos::pow(br, k)/Fak[k]);
                    }
                    outerSum += ((C_2n[n-3])/(Kokkos::pow(r, (2 * n)))) * (1 - (e_br * innerSum)) ;
                }
                uPot = Aexpa - outerSum;
            }
        }
    };

}

#endif