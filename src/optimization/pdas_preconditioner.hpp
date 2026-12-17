#ifndef PHILIP_PDAS_PRECONDITIONER_HPP
#define PHILIP_PDAS_PRECONDITIONER_HPP

#include "ROL_LineSearch.hpp"
#include "ROL_AugmentedLagrangian.hpp"

#include "ROL_Constraint_Partitioned.hpp"
#include "ROL_Objective_SimOpt.hpp"
#include "ROL_SlacklessObjective.hpp"
#include "ROL_KrylovFactory.hpp"

#include <deal.II/lac/full_matrix.h>

#include "optimization/flow_constraints.hpp"
#include "optimization/optimization_utils.hpp"
#include "primal_dual_active_set.hpp"
#include "optimization/dealii_solver_rol_vector.hpp"

namespace {
    constexpr bool USE_SECANT_IN_PRECONDITIONER = true;
    constexpr bool USE_DYNAMIC_CAST = false;
    // Helper function to cast between different types.
    template<typename T_out, typename T_in>
    constexpr T_out cast(T_in& v) {
        if constexpr (USE_DYNAMIC_CAST) {
            return dynamic_cast<T_out>(v);
        } else {
            return static_cast<T_out>(v);
        }
    }
}

//#define REPLACE_INVERSE_WITH_IDENTITY
namespace PHiLiP {

// Class for applying a ROL::LinearOperator to a dealiiSolverVectorWrappingROL
template<typename Real = double>
class Dealii_LinearOperator_From_ROL_LinearOperator
{
    ROL::Ptr<ROL::LinearOperator<Real>> rol_linear_operator;
public:
    Dealii_LinearOperator_From_ROL_LinearOperator(ROL::Ptr<ROL::LinearOperator<Real>> rol_linear_operator)
    : rol_linear_operator(rol_linear_operator)
    { };
    // The wrapper lets deal.ii FGMRES call the ROL::LinearOperator
    void vmult (dealiiSolverVectorWrappingROL<Real>       &dst,
                const dealiiSolverVectorWrappingROL<Real> &src) const
    {
        // Unwrap the dealiiSolverVectorWrappingROL to get the ROL::Vector
        const ROL::Ptr<const ROL::Vector<Real>> src_rol = src.getVector();
        ROL::Ptr<ROL::Vector<Real>> dst_rol = dst.getVector();

        double tol = 1e-15;
        // Multiply the ROL::Vector by the ROL::LinearOperator
        rol_linear_operator->apply(*dst_rol, *src_rol, tol);
    }
};

// Class for applying the inverse of a ROL::LinearOperator to a dealiiSolverVectorWrappingROL
template<typename Real = double>
class Dealii_Preconditioner_From_ROL_LinearOperator
{
    ROL::Ptr<ROL::LinearOperator<Real>> rol_linear_operator;
public:
    Dealii_Preconditioner_From_ROL_LinearOperator(ROL::Ptr<ROL::LinearOperator<Real>> rol_linear_operator)
    : rol_linear_operator(rol_linear_operator)
    { };

    // The wrapper lets deal.ii FGMRES call the inverse of the ROL::LinearOperator
    void vmult (dealiiSolverVectorWrappingROL<Real>       &dst,
                const dealiiSolverVectorWrappingROL<Real> &src) const
    {
        // Unwrap the dealiiSolverVectorWrappingROL o get the ROL::Vector
        const ROL::Ptr<const ROL::Vector<Real>> src_rol = src.getVector();
        ROL::Ptr<ROL::Vector<Real>> dst_rol = dst.getVector();

        double tol = 1e-15;
        // Multiply the ROL::Vector by the inverse of the ROL::LinearOperator
        rol_linear_operator->applyInverse(*dst_rol, *src_rol, tol);
    }

    
};

/// Preconditioners from Biros & Ghattas 2005 with additional constraints.
/** Option to use or ignore second-order term to obtain P4 or P2 preconditioners
 *  Option to use approximate or exact inverses of the Jacobian (transpose) to obtain the Tilde version.
 */
template<typename Real = double>
class PDAS_P24_Constrained_Preconditioner: public ROL::LinearOperator<Real>
{

protected:
    const ROL::Ptr<const ROL::PartitionedVector<Real>>  design_variables_;     ///< Design variables.

    const ROL::Ptr<ROL::Objective_SimOpt<Real>>         objective_;            ///< Objective function.

    const ROL::Ptr<PHiLiP::FlowConstraints<PHILIP_DIM>> state_constraints_; ///< Equality constraints.
    const ROL::Ptr<const ROL::Vector<Real>>             dual_state_;        ///< Lagrange multipliers associated with state coonstraints.

    const ROL::Ptr<ROL::Constraint_Partitioned<Real>>        equality_constraints_simopt_;  ///< Equality constraints.
    const unsigned int n_equality_constraints_;
    const ROL::Ptr<const ROL::PartitionedVector<Real>>             dual_equality_;        ///< Lagrange multipliers associated with other equality coonstraints.

    const ROL::Ptr<ROL::BoundConstraint<Real>>          bound_constraints_;  ///< Equality constraints.
    const ROL::Ptr<const ROL::Vector<Real>>             dual_inequality_;        ///< Lagrange multipliers associated with box-bound constraints.
    const ROL::Ptr<const ROL::Vector<Real> > des_plus_dual_;            ///< Container for primal plus dual variables
    Real bounded_constraint_tolerance_;

    ROL::Ptr<const ROL::Vector_SimOpt<Real>>             simulation_and_control_variables_; ///< Simulation and control design variables.
    ROL::Ptr<const ROL::Vector<Real>>             simulation_variables_; ///< Simulation design variables.
    ROL::Ptr<const ROL::Vector<Real>>             control_variables_;    ///< Control design variables.
    ROL::Ptr<const ROL::Vector<Real>>             slack_variables_;    ///< Slack variables emanating from bounded constraints.
    const ROL::Ptr<ROL::Secant<Real> >                  secant_;               ///< Secant method used to precondition the reduced Hessian.
    /// Use an approximate inverse of the Jacobian and Jacobian transpose using
    /// the preconditioner to obtain the "tilde" operator version of Biros and Ghattas.

protected:
    ROL::Ptr<ROL::Vector<Real>> y1;
    ROL::Ptr<ROL::Vector<Real>> y2;
    ROL::Ptr<ROL::Vector<Real>> y3;
    ROL::Ptr<ROL::Vector<Real>> y4;

    ROL::Ptr<ROL::Vector<Real>> temp_1;
    ROL::Ptr<ROL::Vector<Real>> Lxs_Rsinv_y1;
    ROL::Ptr<ROL::Vector<Real>> Rsinv_y1;

    bool use_second_order_terms_;
    const bool use_approximate_preconditioner_;

    const unsigned int mpi_rank; ///< MPI rank used to reset the deallog depth
    dealii::ConditionalOStream pcout; ///< Parallel std::cout that only outputs on mpi_rank==0
private:
    std::vector<ROL::Ptr<ROL::Vector<Real>>> cx; // cx = h_a
    std::vector<ROL::Ptr<ROL::Vector<Real>>> cs; // cs = h_u
    std::vector<ROL::Ptr<ROL::Vector<Real>>> cs_Rsinv; // cs_Rsinv = h_u Ru^{-1}
    std::vector<ROL::Ptr<ROL::Vector<Real>>> cs_Rsinv_Rx; // cs_Rsinv_Rx = h_u Ru^{-1}Ra
    std::vector<ROL::Ptr<ROL::Vector<Real>>> C; //C == h_a - h_u Ru^{-1}Ra
    std::vector<ROL::Ptr<ROL::Vector<Real>>> C_Lzz; //C_Lzz = C*Lzz
    //std::vector<ROL::Ptr<ROL::Vector<Real>>> C_Lzz_Ct;
    dealii::FullMatrix<double> C_Lzz_Ct; //CB^{-1}C^T
    dealii::FullMatrix<double> C_Lzz_Ct_inv; //(CB^{-1}C^T)^{-1}

    const Real one = 1.0;

public:

    class CLzzC_block : public ROL::LinearOperator<Real> {
        private:
            const std::vector<ROL::Ptr<ROL::Vector<Real>>> &C;
            const ROL::Ptr<ROL::Secant<Real> > secant_;
            const ROL::Ptr<ROL::BoundConstraint<Real>> bound_constraints_;
            const ROL::Ptr<const ROL::Vector<Real> > des_plus_dual_;
            const ROL::Ptr<const ROL::Vector<Real> > control_variables_;
            const ROL::Ptr<ROL::Objective_SimOpt<Real>> objective_;
            const ROL::Ptr<PHiLiP::FlowConstraints<PHILIP_DIM>> state_constraints_;
            const ROL::Ptr<const ROL::Vector<Real>> simulation_variables_;
            const ROL::Ptr<const ROL::Vector<Real>> dual_state_;
            const ROL::Ptr<ROL::Constraint_Partitioned<Real>> equality_constraints_;
            const ROL::Ptr<const ROL::PartitionedVector<Real>> dual_equality_;
            Real bounded_constraint_tolerance_;

            ROL::Ptr<ROL::Vector<Real>> x2_adj_sim_ctl_bnd;
        public:
            CLzzC_block(
              const std::vector<ROL::Ptr<ROL::Vector<Real>>> &C,
              const ROL::Ptr<ROL::Secant<Real> > secant,
              const ROL::Ptr<ROL::BoundConstraint<Real>> bound_constraints,
              const ROL::Ptr<const ROL::Vector<Real> > des_plus_dual,
              const Real constraint_tolerance,
              const ROL::Ptr<const ROL::Vector<Real> > control_variables,
              const ROL::Ptr<ROL::Objective_SimOpt<Real>> objective,
              const ROL::Ptr<PHiLiP::FlowConstraints<PHILIP_DIM>> state_constraints,
              const ROL::Ptr<const ROL::Vector<Real>> simulation_variables,
              const ROL::Ptr<const ROL::Vector<Real>> dual_state,
              const ROL::Ptr<ROL::Constraint_Partitioned<Real>> equality_constraints,
              const ROL::Ptr<const ROL::PartitionedVector<Real>> dual_equality)
              : C(C)
              , secant_(secant)
              , bound_constraints_(bound_constraints)
              , des_plus_dual_(des_plus_dual)
              , control_variables_(control_variables)
              , objective_(objective)
              , state_constraints_(state_constraints)
              , simulation_variables_(simulation_variables)
              , dual_state_(dual_state)
              , equality_constraints_(equality_constraints)
              , dual_equality_(dual_equality)
              , bounded_constraint_tolerance_(constraint_tolerance)
            { 
                // Get the simulation and control design variables from the des_plus_dual_ vector
                const auto &des_plus_dual_partitioned = cast<const ROL::PartitionedVector<Real>&>(*des_plus_dual_);
                x2_adj_sim_ctl_bnd = des_plus_dual_partitioned.get(0)->clone();
            }

            // 
            void apply( ROL::Vector<Real> &Hv, const ROL::Vector<Real> &v, Real &tol ) const
            {
                (void) v;
                (void) tol;
                //MPI_Barrier(MPI_COMM_WORLD);
                //static int ii = 0; (void) ii;
                //std::cout << __PRETTY_FUNCTION__ << " " << ii++ << std::endl;

                const unsigned int neq = C.size();

                const auto &v_partitioned = cast<const ROL::PartitionedVector<Real>&>(v);

                // Break down x2 (control design variable and slack design variables)
                const ROL::Ptr< const ROL::Vector<Real> > x2 = v_partitioned.get(0);
                const auto &x2_partitioned = cast<const ROL::PartitionedVector<Real>&>(*x2);

                ROL::Ptr< const ROL::Vector<Real> > x2_ctl;
                std::vector<ROL::Ptr< const ROL::Vector<Real> >> x2_slk_vec(neq);
                // Get the control design variables from the x2 vector
                unsigned int ith_x2_partition = 0;
                x2_ctl = x2_partitioned.get(ith_x2_partition++);

                // Get the slack design variables from the x2 vector
                for (unsigned int ieq = 0; ieq < neq; ++ieq) {
                    x2_slk_vec[ieq] = x2_partitioned.get(ith_x2_partition++);
                }

                // Break down x4 (multipliers)
                const ROL::Ptr< const ROL::Vector<Real> > x4 = v_partitioned.get(1);
                const auto &x4_partitioned = cast<const ROL::PartitionedVector<Real>&>(*x4);

                unsigned int ith_x4_partition = 0;

                std::vector<ROL::Ptr< const ROL::Vector<Real> >> x4_adj_equ_var(neq);
                ROL::Ptr< const ROL::Vector<Real> > x4_adj_sim_ctl_bnd;
                std::vector<ROL::Ptr< const ROL::Vector<Real> >> x4_adj_slk_bnd(neq);
                
                // Get the multipliers of the extra equalityconstraints
                for (unsigned int ieq = 0; ieq < neq; ++ieq) {
                    x4_adj_equ_var[ieq] = x4_partitioned.get(ith_x4_partition++);
                    //std::cout << "x4_adj_equ_var " << ieq << " norm: " << x4_adj_equ_var[ieq]->norm() << std::endl;
                }
                // Get the bound multiplier on the flow and constraint vector
                x4_adj_sim_ctl_bnd = x4_partitioned.get(ith_x4_partition++);

                // Get the bound multiplier on the slack variables
                for (unsigned int ieq = 0; ieq < neq; ++ieq) {
                    x4_adj_slk_bnd[ieq] = x4_partitioned.get(ith_x4_partition++);
                }

                // Cast the Hv vector to a partitioned vector
                auto &Hv_partitioned = cast<ROL::PartitionedVector<Real>&>(Hv);

                // Break down y2 (RHS for multipliers)
                const ROL::Ptr< ROL::Vector<Real> > y2 = Hv_partitioned.get(0);
                auto &y2_partitioned = cast<ROL::PartitionedVector<Real>&>(*y2);

                unsigned int ith_y2_partition = 0;

                std::vector<ROL::Ptr< ROL::Vector<Real> >> y2_adj_equ_var(neq);
                ROL::Ptr< ROL::Vector<Real> > y2_adj_sim_ctl_bnd;
                std::vector<ROL::Ptr< ROL::Vector<Real> >> y2_adj_slk_bnd(neq);
                // Get the RHS for the multipliers of the extra equalityconstraints
                for (unsigned int ieq = 0; ieq < neq; ++ieq) {
                    y2_adj_equ_var[ieq] = y2_partitioned.get(ith_y2_partition++);
                }
                // Get the RHS for the bound multiplier on the flow and constraint vector
                y2_adj_sim_ctl_bnd = y2_partitioned.get(ith_y2_partition++);
                // Get the RHS for the bound multiplier on the slack design variables
                for (unsigned int ieq = 0; ieq < neq; ++ieq) {
                    y2_adj_slk_bnd[ieq] = y2_partitioned.get(ith_y2_partition++);
                }

                // Break down y3 (RHS for control design variable and slack design variables)
                const ROL::Ptr< ROL::Vector<Real> > y3 = Hv_partitioned.get(1);
                auto &y3_partitioned = cast<ROL::PartitionedVector<Real>&>(*y3);

                ROL::Ptr< ROL::Vector<Real> > y3_ctl;
                std::vector<ROL::Ptr< ROL::Vector<Real> >> y3_slk_vec(neq);

                unsigned int ith_y3_partition = 0;
                // Get the RHS for the control design variable
                y3_ctl = y3_partitioned.get(ith_y3_partition++);
                // Get the RHS for the slack design variables
                for (unsigned int ieq = 0; ieq < neq; ++ieq) {
                    y3_slk_vec[ieq] = y3_partitioned.get(ith_y3_partition++);
                }

                const Real one = 1.0;
                //////////// Compute y2 ////////////
                y2->zero();
                // Compute the RHS for the multipliers of the extra equalityconstraints
                for (unsigned int ieq = 0; ieq < neq; ++ieq) {
                    const Real cx_dot_dx = C[ieq]->dot(*x2_ctl);
                    y2_adj_equ_var[ieq]->setScalar(cx_dot_dx);
                    y2_adj_equ_var[ieq]->axpy(-one, *x2_slk_vec[ieq]);
                }

                const auto &des_plus_dual_partitioned = cast<const ROL::PartitionedVector<Real>&>(*des_plus_dual_);

                ROL::Vector_SimOpt<Real> &x2_adj_sim_ctl_bnd_simopt = cast<ROL::Vector_SimOpt<Real>&>(*x2_adj_sim_ctl_bnd);
                ROL::Ptr<ROL::Vector<Real>> x2_adj_sim_bnd = x2_adj_sim_ctl_bnd_simopt.get_1();
                ROL::Ptr<ROL::Vector<Real>> x2_adj_ctl_bnd = x2_adj_sim_ctl_bnd_simopt.get_2();

                x2_adj_sim_bnd->zero();
                x2_adj_ctl_bnd->set(*x2_ctl);
                
                // Compute the RHS for the bound multiplier on the flow and constraint vector
                std::vector<ROL::Ptr<ROL::Vector<Real>>> y2_dual_inequality_stdvec(des_plus_dual_partitioned.numVectors());
                y2_dual_inequality_stdvec[0] = x2_adj_sim_ctl_bnd->clone();
                y2_dual_inequality_stdvec[0]->set( *x2_adj_sim_ctl_bnd );
                for (unsigned int ieq = 0; ieq < neq; ++ieq) {
                    y2_dual_inequality_stdvec[ieq+1] = x2_slk_vec[ieq]->clone();
                    y2_dual_inequality_stdvec[ieq+1]->set( *(x2_slk_vec[ieq]) );
                }
                ROL::PartitionedVector<Real> y2_dual_inequality_partitioned(y2_dual_inequality_stdvec);

                Real bnd_tol = bounded_constraint_tolerance_;
                bound_constraints_->pruneInactive(y2_dual_inequality_partitioned, *des_plus_dual_, bnd_tol);
                // Set the RHS for the bound multiplier on the flow and constraint vector
                y2_adj_sim_ctl_bnd->set(*(y2_dual_inequality_partitioned.get(0)));

                // Set the RHS for the bound multiplier on the slack design variables
                for (unsigned int ieq = 0; ieq < neq; ++ieq) {
                    y2_adj_slk_bnd[ieq]->set(*(y2_dual_inequality_partitioned.get(ieq+1)));
                }

                //////////// Compute y3 ////////////
                std::vector<ROL::Ptr<ROL::Vector<Real>>> x4_des_dual_vec(des_plus_dual_partitioned.numVectors());
                x4_des_dual_vec[0] = x4_adj_sim_ctl_bnd->clone();
                x4_des_dual_vec[0]->set(*x4_adj_sim_ctl_bnd);
                for (unsigned int ieq = 0; ieq < neq; ++ieq) {
                    x4_des_dual_vec[ieq+1] = x4_adj_slk_bnd[ieq]->clone();
                    x4_des_dual_vec[ieq+1]->set(*(x4_adj_slk_bnd[ieq]));
                }
                ROL::PartitionedVector<Real> x4_active_des_dual_inequality(x4_des_dual_vec);
                bound_constraints_->pruneInactive(x4_active_des_dual_inequality, *des_plus_dual_, bnd_tol);
                ROL::Vector<Real> &x4_active_ctl_sim_dual_inequality = *(x4_active_des_dual_inequality.get(0));
                ROL::Vector_SimOpt<Real> &x4_active_des_dual_inequality_simopt = cast<ROL::Vector_SimOpt<Real>&>(x4_active_ctl_sim_dual_inequality);
                ROL::Vector<Real> &x4_active_ctl_dual_inequality = *(x4_active_des_dual_inequality_simopt.get_2());
                // compute B x2
                if (USE_SECANT_IN_PRECONDITIONER) {
                    secant_->applyB( *y3_ctl, *x2_ctl);
                } else {
                    // Laa
                    objective_->hessVec_22(*y3_ctl, *x2_ctl, *simulation_variables_, *control_variables_, tol);
                    auto RaaV = y3_ctl->clone();
                    state_constraints_->applyAdjointHessian_22(*RaaV, *dual_state_, *x2_ctl, *simulation_variables_, *control_variables_, tol);
                    y3_ctl->plus(*RaaV);
                    auto HaaV = y3_ctl->clone();
                    for (unsigned int ieq = 0; ieq < neq; ++ ieq) {
                        auto &h = cast<ROL::Constraint_SimOpt<Real>&>(*equality_constraints_->get(ieq));
                        h.applyAdjointHessian_22(*HaaV, *dual_equality_->get(ieq), *x2_ctl, *simulation_variables_, *control_variables_, tol);
                        y3_ctl->plus(*HaaV);
                    }
                    // LauRu^-1Ra v 
                    auto RaV = simulation_variables_->clone();
                    state_constraints_->applyJacobian_2(*RaV, *x2_ctl, *simulation_variables_, *control_variables_, tol);
                    auto RuInvRaV = RaV->clone();
                    state_constraints_->applyInverseJacobian_1(*RuInvRaV, *RaV, *simulation_variables_, *control_variables_, tol);

                    auto FauRuInvRaV = y3_ctl->clone();
                    objective_->hessVec_21(*FauRuInvRaV, *RuInvRaV, *simulation_variables_, *control_variables_, tol);
                    y3_ctl->axpy(-one, *FauRuInvRaV); 

                    auto RauRuInvRaV = y3_ctl->clone();
                    state_constraints_->applyAdjointHessian_12(*RauRuInvRaV, *dual_state_, *RuInvRaV, *simulation_variables_, *control_variables_, tol);
                    y3_ctl->axpy(-one, *RauRuInvRaV);

                    auto HauRuInvRaV = y3_ctl->clone();
                    for (unsigned int ieq = 0; ieq < neq; ++ ieq) {
                        auto &h = cast<ROL::Constraint_SimOpt<Real>&>(*equality_constraints_->get(ieq));
                        h.applyAdjointHessian_12(*HauRuInvRaV, *dual_equality_->get(ieq), *RuInvRaV, *simulation_variables_, *control_variables_, tol);
                        y3_ctl->axpy(-one, *HauRuInvRaV);
                    }

                    // RaTRu^-T(LuaV)
                    auto LuaV = simulation_variables_->clone();
                    objective_->hessVec_12(*LuaV, *x2_ctl, *simulation_variables_, *control_variables_, tol);
                    auto RuaV = simulation_variables_->clone();
                    state_constraints_->applyAdjointHessian_21(*RuaV, *dual_state_, *x2_ctl, *simulation_variables_, *control_variables_, tol);
                    LuaV->plus(*RuaV);
                    auto HuaV = simulation_variables_->clone();
                    for (unsigned int ieq = 0; ieq < neq; ++ ieq) {
                        auto &h = cast<ROL::Constraint_SimOpt<Real>&>(*equality_constraints_->get(ieq));
                        h.applyAdjointHessian_21(*HuaV, *dual_equality_->get(ieq), *x2_ctl, *simulation_variables_, *control_variables_, tol);
                        LuaV->plus(*HuaV);
                    }
                    auto RuInvTLuaV = simulation_variables_->clone();
                    state_constraints_->applyInverseAdjointJacobian_1(*RuInvTLuaV, *LuaV, *simulation_variables_, *control_variables_, tol);
                    auto RaTRuInvTLuaV = y3_ctl->clone();
                    state_constraints_->applyAdjointJacobian_2(*RaTRuInvTLuaV, *RuInvTLuaV, *simulation_variables_, *control_variables_, tol);
                    y3_ctl->axpy(-one, *RaTRuInvTLuaV);

                    // + Ra^T Ru^{-T} L_uu s
                    auto Luu_s = simulation_variables_->clone();
                    objective_->hessVec_11(*Luu_s, *RuInvRaV, *simulation_variables_, *control_variables_, tol);
                    auto Ruu_s = simulation_variables_->clone();
                    state_constraints_->applyAdjointHessian_11(
                        *Ruu_s, *dual_state_, *RuInvRaV, *simulation_variables_, *control_variables_, tol);
                    Luu_s->plus(*Ruu_s);
                    auto Huu_s = simulation_variables_->clone();
                    for (unsigned int ieq = 0; ieq < neq; ++ieq) {
                        auto &h = cast<ROL::Constraint_SimOpt<Real>&>(*equality_constraints_->get(ieq));
                        h.applyAdjointHessian_11(
                            *Huu_s, *dual_equality_->get(ieq), *RuInvRaV,
                            *simulation_variables_, *control_variables_, tol);
                        Luu_s->plus(*Huu_s);
                    }
                    auto RuTinv_Luu_s = simulation_variables_->clone();
                    state_constraints_->applyInverseAdjointJacobian_1(
                        *RuTinv_Luu_s, *Luu_s, *simulation_variables_, *control_variables_, tol);
                    auto RaT_RuTinv_Luu_s = y3_ctl->clone();
                    state_constraints_->applyAdjointJacobian_2(
                        *RaT_RuTinv_Luu_s, *RuTinv_Luu_s, *simulation_variables_, *control_variables_, tol);
                    y3_ctl->plus(*RaT_RuTinv_Luu_s);
                }

                // compute y3 = y3 + C^T x4
                for (unsigned int ieq = 0; ieq < neq; ++ieq) {
                    const ROL::SingletonVector<Real> &x4_adj_equ_var_singleton = cast<const ROL::SingletonVector<Real>&>(*x4_adj_equ_var[ieq]);
                    y3_ctl->axpy(x4_adj_equ_var_singleton.getValue(), *C[ieq]);
                }
                y3_ctl->axpy(one, x4_active_ctl_dual_inequality);
                (void)x4_active_ctl_dual_inequality;

                // Compute the RHS for the slack design variables
                for (unsigned int ieq = 0; ieq < neq; ++ieq) {
                    y3_slk_vec[ieq]->set(*x4_adj_equ_var[ieq]);
                    y3_slk_vec[ieq]->scale(-one);
                    y3_slk_vec[ieq]->axpy(one, *x4_active_des_dual_inequality.get(ieq+1));
                }
                //y3->set(*x2);
                //MPI_Barrier(MPI_COMM_WORLD);
                //std::cout << __PRETTY_FUNCTION__ << " " << ii++ << std::endl;

                //std::cout << "Done applying CLzzC_block..." << std::endl;
                //std::abort();
            }
    };

    class Identity_Preconditioner_FlipVectors : public ROL::LinearOperator<Real> {
        public:
          void apply( ROL::Vector<Real> &Hv, const ROL::Vector<Real> &v, Real &tol ) const
          {
              applyInverse( Hv, v, tol );
          }
          void applyInverse( ROL::Vector<Real> &Hv, const ROL::Vector<Real> &v, Real &tol ) const
          {
              //MPI_Barrier(MPI_COMM_WORLD);
              (void) v;
              (void) tol;
              //static int ii = 0;
              //std::cout << __PRETTY_FUNCTION__ << " " << ii++ << std::endl;

              const auto &v_partitioned = cast<const ROL::PartitionedVector<Real>&>(v);
              const ROL::Ptr< const ROL::Vector<Real> > x2 = v_partitioned.get(0);
              const ROL::Ptr< const ROL::Vector<Real> > x4 = v_partitioned.get(1);

              auto &Hv_partitioned = cast<ROL::PartitionedVector<Real>&>(Hv);
              const ROL::Ptr< ROL::Vector<Real> > y2 = Hv_partitioned.get(0);
              const ROL::Ptr< ROL::Vector<Real> > y3 = Hv_partitioned.get(1);

              // std::cout << " x2->dimension() " << x2->dimension() << std::endl;
              // std::cout << " x4->dimension() " << x4->dimension() << std::endl;

              // std::cout << " y2->dimension() " << y2->dimension() << std::endl;
              // std::cout << " y3->dimension() " << y3->dimension() << std::endl;

              const auto &x2_partitioned = cast<const ROL::PartitionedVector<Real>&>(*x2); (void) x2_partitioned;
              const auto &x4_partitioned = cast<const ROL::PartitionedVector<Real>&>(*x4); (void) x4_partitioned;

              auto &y2_partitioned = cast<ROL::PartitionedVector<Real>&>(*y2); (void) y2_partitioned;
              auto &y3_partitioned = cast<ROL::PartitionedVector<Real>&>(*y3); (void) y3_partitioned;
              // std::cout << " x2_partitioned->numVectors() " << x2_partitioned.numVectors() << std::endl;
              // std::cout << " x4_partitioned->numVectors() " << x4_partitioned.numVectors() << std::endl;
              // std::cout << " y2_partitioned->numVectors() " << y2_partitioned.numVectors() << std::endl;
              // std::cout << " y3_partitioned->numVectors() " << y3_partitioned.numVectors() << std::endl;


              // MPI_Barrier(MPI_COMM_WORLD);
              // std::cout << __PRETTY_FUNCTION__ << " " << ii++ << std::endl;

              y2->set(*x4);
              y3->set(*x2);
          }
    };

    ROL::Ptr<const ROL::Vector<Real>> extract_simulation_variables( const ROL::PartitionedVector<Real> &design_variables )
    {
        const unsigned int nvecs = design_variables.numVectors();
        if (nvecs < 2) std::abort();

        ROL::Ptr<const ROL::Vector<Real>> non_slack_variables = design_variables[0];
        ROL::Ptr<const ROL::Vector<Real>> non_slack_variables_simopt = ROL::makePtrFromRef<const ROL::Vector_SimOpt<Real>>(cast<const ROL::Vector_SimOpt<Real>&>(*non_slack_variables));
        return non_slack_variables_simopt->get_1();
    }
    ROL::Ptr<const ROL::Vector<Real>> extract_control_variables( const ROL::PartitionedVector<Real> &design_variables ) const
    {
        //MPI_Barrier(MPI_COMM_WORLD);
        const unsigned int nvecs = design_variables.numVectors();
        if (nvecs < 2) std::abort();

        ROL::Ptr<const ROL::Vector<Real>> non_slack_variables = design_variables.get(0);
        ROL::Ptr<const ROL::Vector_SimOpt<Real>> non_slack_variables_simopt = ROL::makePtrFromRef<const ROL::Vector_SimOpt<Real>>(cast<const ROL::Vector_SimOpt<Real>&>(*non_slack_variables));
        return non_slack_variables_simopt->get_2();
    }

    ROL::Ptr<const ROL::PartitionedVector<Real>> extract_slacks( const ROL::PartitionedVector<Real> &design_variables ) const
    {
        //MPI_Barrier(MPI_COMM_WORLD);
        std::vector<ROL::Ptr<ROL::Vector<Real>>> slack_vecs;
        const unsigned int n_vec = design_variables.numVectors();
        for (unsigned int i_vec = 1; i_vec < n_vec; ++i_vec) {
            slack_vecs.push_back( design_variables.get(i_vec)->clone() );
            slack_vecs[i_vec-1]->set( *(design_variables.get(i_vec)) );
        }
        ROL::Ptr<const ROL::PartitionedVector<Real>> slack_variables_partitioned = ROL::makePtr<const ROL::PartitionedVector<Real>> (slack_vecs);
        return slack_variables_partitioned;
    }

    std::vector<ROL::Ptr<ROL::Vector<Real>>> extract_nonsim_dual_equality( const ROL::PartitionedVector<Real> &dual_equality ) const
    {
        std::vector<ROL::Ptr<ROL::Vector<Real>>> nonsim_dual_equality;
        const unsigned int n_vec = dual_equality.numVectors();
        for (unsigned int i_vec = 1; i_vec < n_vec; ++i_vec) {
            nonsim_dual_equality.push_back( dual_equality.get(i_vec)->clone() );
            nonsim_dual_equality[i_vec-1]->set( *(dual_equality.get(i_vec)) );
        }
        return nonsim_dual_equality;
    }

    ROL::Ptr<const ROL::PartitionedVector<Real>> extract_control_and_slacks( const ROL::PartitionedVector<Real> &design_variables ) const
    {
        //MPI_Barrier(MPI_COMM_WORLD);
        ROL::Ptr<const ROL::Vector<Real>> ctl_variables = extract_control_variables( design_variables );

        std::vector<ROL::Ptr<ROL::Vector<Real>>> slack_vecs;

        slack_vecs.push_back( ctl_variables->clone() );
        slack_vecs[0]->set( *ctl_variables );

        const unsigned int n_vec = design_variables.numVectors();
        for (unsigned int i_vec = 1; i_vec < n_vec; ++i_vec) {
            slack_vecs.push_back( design_variables.get(i_vec)->clone() );
            slack_vecs[i_vec]->set( *(design_variables.get(i_vec)) );
        }
        ROL::Ptr<const ROL::PartitionedVector<Real>> slack_variables_partitioned = ROL::makePtr<const ROL::PartitionedVector<Real>> (slack_vecs);
        return slack_variables_partitioned;
    }

    // Non-const version
    ROL::Ptr<ROL::Vector<Real>> extract_control_variables( ROL::PartitionedVector<Real> &design_variables ) const
    {
        //MPI_Barrier(MPI_COMM_WORLD);
        const unsigned int nvecs = design_variables.numVectors();
        if (nvecs < 2) std::abort();

        ROL::Ptr<ROL::Vector<Real>> non_slack_variables = design_variables.get(0);
        ROL::Ptr<ROL::Vector_SimOpt<Real>> non_slack_variables_simopt = ROL::makePtrFromRef<ROL::Vector_SimOpt<Real>>(cast<ROL::Vector_SimOpt<Real>&>(*non_slack_variables));
        return non_slack_variables_simopt->get_2();
    }
    // Non-const version
    ROL::Ptr<ROL::PartitionedVector<Real>> extract_control_and_slacks( ROL::PartitionedVector<Real> &design_variables ) const
    {
        //MPI_Barrier(MPI_COMM_WORLD);
        ROL::Ptr<ROL::Vector<Real>> ctl_variables = extract_control_variables( design_variables );

        std::vector<ROL::Ptr<ROL::Vector<Real>>> slack_vecs;

        slack_vecs.push_back( ctl_variables->clone() );
        slack_vecs[0]->set( *ctl_variables );

        const unsigned int n_vec = design_variables.numVectors();
        for (unsigned int i_vec = 1; i_vec < n_vec; ++i_vec) {
            slack_vecs.push_back( design_variables.get(i_vec)->clone() );
            slack_vecs[i_vec]->set( *(design_variables.get(i_vec)) );
        }
        ROL::Ptr<ROL::PartitionedVector<Real>> slack_variables_partitioned = ROL::makePtr<ROL::PartitionedVector<Real>> (slack_vecs);
        return slack_variables_partitioned;
    }

    /// Constructor.
    PDAS_P24_Constrained_Preconditioner(
        const ROL::Ptr<const ROL::Vector<Real>>             design_variables,
        const ROL::Ptr<ROL::Objective_SimOpt<Real>>         objective_simopt,
        const ROL::Ptr<ROL::Constraint<Real>>               state_constraints,
        const ROL::Ptr<const ROL::Vector<Real>>             dual_state,
        const ROL::Ptr<ROL::Constraint_Partitioned<Real>>   equality_constraints,
        const ROL::Ptr<const ROL::PartitionedVector<Real>>  dual_equality,
        const ROL::Ptr<ROL::BoundConstraint<Real>>          bound_constraints,
        const ROL::Ptr<const ROL::Vector<Real>>             dual_inequality,
        const ROL::Ptr<const ROL::Vector<Real>>             des_plus_dual,
        const Real                                          constraint_tolerance,
        const ROL::Ptr<ROL::Secant<Real> >                  secant,
        const bool use_second_order_terms = true,
        const bool use_approximate_preconditioner = false)
        : design_variables_ (ROL::makePtrFromRef<const ROL::PartitionedVector<Real>>(cast<const ROL::PartitionedVector<Real>&>(*design_variables)))
        , objective_(objective_simopt)
        , state_constraints_(ROL::makePtrFromRef<PHiLiP::FlowConstraints<PHILIP_DIM>>(cast<PHiLiP::FlowConstraints<PHILIP_DIM>&>(*state_constraints)))
        , dual_state_(dual_state)
        , equality_constraints_simopt_(equality_constraints)
        , n_equality_constraints_(dual_equality->numVectors())
        , dual_equality_(dual_equality)
        , bound_constraints_(bound_constraints)
        , dual_inequality_(dual_inequality)
        , des_plus_dual_(des_plus_dual)
        , bounded_constraint_tolerance_(constraint_tolerance)
        , secant_(secant)
        , use_second_order_terms_(use_second_order_terms)
        , use_approximate_preconditioner_(use_approximate_preconditioner)
        , mpi_rank(dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD))
        , pcout(std::cout, mpi_rank==0)
        , cx(n_equality_constraints_)
        , cs(n_equality_constraints_)
        , cs_Rsinv(n_equality_constraints_)
        , cs_Rsinv_Rx(n_equality_constraints_)
        , C(n_equality_constraints_)
        , C_Lzz(n_equality_constraints_)
        , C_Lzz_Ct(n_equality_constraints_)
        , C_Lzz_Ct_inv(n_equality_constraints_)
    {
        //MPI_Barrier(MPI_COMM_WORLD);
        //if(mpi_rank==0) std::cout << __PRETTY_FUNCTION__ << std::endl;
        //std::cout << "n_equality_constraints_ " << n_equality_constraints_ << std::endl;
        //const unsigned int n_other_dual = dual_equality_->dimension();
        //std::cout << "n_other_dual " << n_other_dual << std::endl;
        //std::abort();

        // Get the simulation and control design variables from the design_variables_ vector
        simulation_and_control_variables_ = ROL::makePtrFromRef(cast<const ROL::Vector_SimOpt<Real>&> (*(design_variables_->get(0))));
        simulation_variables_ = simulation_and_control_variables_->get_1();
        control_variables_ = simulation_and_control_variables_->get_2();

        const int error_precond1 = state_constraints_->construct_JacobianPreconditioner_1(*simulation_variables_, *control_variables_);
        const int error_precond2 = state_constraints_->construct_AdjointJacobianPreconditioner_1(*simulation_variables_, *control_variables_);
        assert(error_precond1 == 0);
        assert(error_precond2 == 0);
        (void) error_precond1;
        (void) error_precond2;

        // Get the slack design variables from the design_variables_ vector
        std::vector<ROL::Ptr<ROL::Vector<Real>>> slack_vecs;
        const unsigned int n_vec = design_variables_->numVectors();
        for (unsigned int i_vec = 1; i_vec < n_vec; ++i_vec) {
            slack_vecs.push_back( design_variables_->get(i_vec)->clone() );
            slack_vecs[i_vec-1]->set( *(design_variables_->get(i_vec)) );
        }
        ROL::PartitionedVector<Real> slack_variables_partitioned (slack_vecs);
        slack_variables_ = ROL::makePtrFromRef(slack_variables_partitioned);

        initialize_constraint_sensitivities();
    };

    // Precompute the C and D (C and cs_Rsinv)
    void initialize_constraint_sensitivities()
    {
        Real tol = 1e-15;
        for(unsigned int i = 0; i < n_equality_constraints_; ++ i) {

            ROL::Ptr<ROL::Vector<Real>> input_one = dual_equality_->get(i)->clone();
            if (input_one->dimension() != 1) {
                std::cout << "Aborting. The current implementation allows for additional scalar constraints, not vector constraints" << std::endl;
                std::cout << "If vector constraints are used, please break them down into scalars. " << std::endl;
                std::cout << "Othewise, the follow evaluation of the constraints' derivatives are combined into a vector instead of a matrix. " << std::endl;
                std::abort();
            }
            input_one->setScalar(one);

            const ROL::Ptr<ROL::Constraint<Real>> i_con = equality_constraints_simopt_->get(i);
            ROL::Constraint_SimOpt<Real> &i_con_simopt = cast<ROL::Constraint_SimOpt<Real>&>(*i_con);
            ROL::Ptr<ROL::Vector<Real>> i_cs = simulation_variables_->clone();
            i_con_simopt.applyAdjointJacobian_1(*i_cs, *input_one, *simulation_variables_, *control_variables_, tol);

            cs[i] = i_cs->clone();
            cs[i]->set(*i_cs);

            state_constraints_->applyInverseAdjointJacobian_1(*i_cs, *(cs[i]), *simulation_variables_, *control_variables_, tol);
#ifdef REPLACE_INVERSE_WITH_IDENTITY
            i_cs->set(*(cs[i]));
#endif

            cs_Rsinv[i] = i_cs->clone();
            cs_Rsinv[i]->set(*i_cs);


            ROL::Ptr<ROL::Vector<Real>> i_cx = control_variables_->clone();

            i_con_simopt.applyAdjointJacobian_2(*i_cx, *input_one, *simulation_variables_, *control_variables_, tol);

            cx[i] = i_cx->clone();
            cx[i]->set(*i_cx);


            state_constraints_->applyAdjointJacobian_2(*i_cx, *(cs_Rsinv[i]), *simulation_variables_, *control_variables_, tol);
            cs_Rsinv_Rx[i] = i_cx->clone();
            cs_Rsinv_Rx[i]->set(*i_cx);

            C[i] = cx[i]->clone();
            C[i]->set(*cx[i]);
            C[i]->axpy(-one,*cs_Rsinv_Rx[i]);

            C_Lzz[i] = cx[i]->clone();
            secant_->applyH(*C_Lzz[i],*C[i]);
            //C_Lzz[i]->set(*C[i]);
            std::cout << "Applying actualB^-1 " << std::endl;

        }
        for(unsigned int i = 0; i < n_equality_constraints_; ++i) {
            for(unsigned int j = 0; j < n_equality_constraints_; ++j) {
                C_Lzz_Ct[i][j] = C_Lzz[i]->dot(*C[j]);
            }
        }
        C_Lzz_Ct_inv.invert(C_Lzz_Ct);
    }

    void apply( ROL::Vector<Real> &output, const ROL::Vector<Real> &input, Real &/*tol*/ ) const
    {
        (void) output;
        (void) input;
    }

    /// Application of KKT preconditionner on vector input outputted into output.
    //void vmult (dealiiSolverVectorWrappingROL<Real>       &output,
    //            const dealiiSolverVectorWrappingROL<Real> &input) const
    
    // Compute the ouput = P^-1 * input
    void applyInverse( ROL::Vector<Real> &output, const ROL::Vector<Real> &input, Real &tol ) const
    {
        output.set(input);

        // Split input vector
        //const ROL::Ptr<const ROL::Vector<Real>> input_rol = input.getVector();
        const ROL::Ptr<const ROL::Vector<Real>> input_rol = ROL::makePtrFromRef(input);
        const auto &input_partitioned = cast<const ROL::PartitionedVector<Real>&>(*input_rol);
        // KKT input: design [flow, controls, slacks], equality multipliers, bound multipliers.
        const ROL::Ptr< const ROL::Vector<Real> > input_design           = input_partitioned.get(0);
        const ROL::Ptr< const ROL::Vector<Real> > input_dual_equality    = input_partitioned.get(1);
        const ROL::Ptr< const ROL::Vector<Real> > input_dual_inequality  = input_partitioned.get(2);

        // Non-slack design block is SimOpt: get_1() = flow state u, get_2() = FFD controls α.
        const ROL::Ptr< const ROL::Vector<Real> > input_design_sim_ctl = (cast<const ROL::PartitionedVector<Real>&>(*input_design)).get(0);
        const ROL::Ptr< const ROL::Vector<Real> > input_design_simulation = (cast<const ROL::Vector_SimOpt<Real>&>(*input_design_sim_ctl)).get_1();
        const ROL::Ptr< const ROL::Vector<Real> > input_design_control    = (cast<const ROL::Vector_SimOpt<Real>&>(*input_design_sim_ctl)).get_2();

        // Equality multipliers: block 0 is the flow adjoint ψ. The rest are h_i multipliers λ.
        const ROL::Ptr< const ROL::Vector<Real> > input_simdual_equality = (cast<const ROL::PartitionedVector<Real>&>(*input_dual_equality)).get(0);
        std::vector<ROL::Ptr<ROL::Vector<Real>>> input_nonsimdual_stdvec = extract_nonsim_dual_equality( cast<const ROL::PartitionedVector<Real>&>(*input_dual_equality) );
        
        // Construct z4
        const ROL::PartitionedVector<Real> &input_dual_inequality_partitioned = cast<const ROL::PartitionedVector<Real>&>(*input_dual_inequality);
        const unsigned int n_vec_dual_inequality = input_dual_inequality_partitioned.numVectors();
        for (unsigned int i_vec = 0; i_vec < n_vec_dual_inequality; ++i_vec) {
            input_nonsimdual_stdvec.push_back(input_dual_inequality_partitioned.get(i_vec)->clone());
            input_nonsimdual_stdvec.back()->set(*(input_dual_inequality_partitioned.get(i_vec)));
        }
        const ROL::Ptr< const ROL::PartitionedVector<Real> > input_nonsimdual = ROL::makePtr<const ROL::PartitionedVector<Real>> (input_nonsimdual_stdvec);

        // KKT output: design [flow, controls, slacks], equality multipliers, bound multipliers.
        auto &output_partitioned = cast<ROL::PartitionedVector<Real>&>(output);
        const ROL::Ptr<       ROL::Vector<Real> > output_design          = output_partitioned.get(0);
        const ROL::Ptr<       ROL::Vector<Real> > output_dual_equality   = output_partitioned.get(1);
        const ROL::Ptr<       ROL::Vector<Real> > output_dual_inequality = output_partitioned.get(2);

        // Non-slack design block is SimOpt: get_1() = flow state u, get_2() = FFD controls α.
        const ROL::Ptr< ROL::Vector<Real> > output_design_sim_ctl = (cast<ROL::PartitionedVector<Real>&>(*output_design)).get(0);
        const ROL::Ptr< ROL::Vector<Real> > output_design_simulation = (cast<ROL::Vector_SimOpt<Real>&>(*output_design_sim_ctl)).get_1();
        const ROL::Ptr< ROL::Vector<Real> > output_design_control    = (cast<ROL::Vector_SimOpt<Real>&>(*output_design_sim_ctl)).get_2();

        // Equality multipliers: block 0 is the flow adjoint ψ. The rest are h_i multipliers λ.
        const ROL::Ptr< ROL::Vector<Real> > output_simdual_equality = (cast<ROL::PartitionedVector<Real>&>(*output_dual_equality)).get(0);
        std::vector<ROL::Ptr<ROL::Vector<Real>>> output_nonsimdual_stdvec = extract_nonsim_dual_equality( cast<ROL::PartitionedVector<Real>&>(*output_dual_equality) );
        
        // Construct x4
        ROL::PartitionedVector<Real> &output_dual_inequality_partitioned = cast<ROL::PartitionedVector<Real>&>(*output_dual_inequality);
        for (unsigned int i_vec = 0; i_vec < n_vec_dual_inequality; ++i_vec) {
            output_nonsimdual_stdvec.push_back(output_dual_inequality_partitioned.get(i_vec)->clone());
            output_nonsimdual_stdvec.back()->set(*(output_dual_inequality_partitioned.get(i_vec)));
        }
        const ROL::Ptr< ROL::PartitionedVector<Real> > output_nonsimdual = ROL::makePtr<ROL::PartitionedVector<Real>> (output_nonsimdual_stdvec);

        // Construct z (input)
        const ROL::Ptr< const ROL::Vector<Real> >            z1 = input_design_simulation;
        const ROL::Ptr< const ROL::PartitionedVector<Real> > z2 = extract_control_and_slacks(cast<const ROL::PartitionedVector<Real> &> (*input_design));
        const ROL::Ptr< const ROL::Vector<Real> >            z3 = input_simdual_equality;
        const ROL::Ptr< const ROL::PartitionedVector<Real> > z4 = input_nonsimdual;

        // Construct x (final output)
        const ROL::Ptr< ROL::Vector<Real> >                  x1 = output_design_simulation;
        const ROL::Ptr< ROL::PartitionedVector<Real> >       x2 = extract_control_and_slacks(cast<ROL::PartitionedVector<Real> &> (*output_design));
        const ROL::Ptr< ROL::Vector<Real> >                  x3 = output_simdual_equality;
        const ROL::Ptr< ROL::PartitionedVector<Real> >       x4 = output_nonsimdual;

        // Construct y (first output)
        const ROL::Ptr< ROL::Vector<Real> >                  y1 = z3->clone();
        const ROL::Ptr< ROL::PartitionedVector<Real> >       y2 = ROL::makePtr<ROL::PartitionedVector<Real>>(cast<ROL::PartitionedVector<Real>&>(*z4->clone()));
        const ROL::Ptr< ROL::PartitionedVector<Real> >       y3 = ROL::makePtr<ROL::PartitionedVector<Real>>(cast<ROL::PartitionedVector<Real>&>(*z2->clone()));
        const ROL::Ptr< ROL::Vector<Real> >                  y4 = z1->clone();

        //////////// Compute y1 ////////////
        y1->set(*z3);

        //////////// Compute y2 ////////////
        const ROL::Ptr< ROL::Vector<Real> > Rsinv_y1 = y1->clone();
        if (use_approximate_preconditioner_) {
            state_constraints_->applyInverseJacobianPreconditioner_1(*Rsinv_y1, *y1, *simulation_variables_, *control_variables_, tol);
        } else {
            state_constraints_->applyInverseJacobian_1(*Rsinv_y1, *y1, *simulation_variables_, *control_variables_, tol);
        }
#ifdef REPLACE_INVERSE_WITH_IDENTITY
        Rsinv_y1->set(*y1);
#endif

        y2->set(*z4);
        const ROL::Ptr< ROL::Vector<Real> > cs_Rsinv_y1 = y2->clone();
        cs_Rsinv_y1->zero();

        for(unsigned int i = 0; i < n_equality_constraints_; ++ i) {
            const ROL::Ptr<ROL::Constraint<Real>> i_con = equality_constraints_simopt_->get(i);
            ROL::Constraint_SimOpt<Real> &i_con_simopt = cast<ROL::Constraint_SimOpt<Real>&>(*i_con);
            (void) i_con_simopt;
            ROL::Vector<Real> &i_vec_out = *((cast<ROL::PartitionedVector<Real>&>(*cs_Rsinv_y1)).get(i));
            i_con_simopt.applyJacobian_1(i_vec_out, *Rsinv_y1, *simulation_variables_, *control_variables_, tol);
        }

        y2->axpy(-one, *cs_Rsinv_y1);

        //////////// Compute y4 ////////////
        y4->set(*z1);
        // if (use_second_order_terms_) {
        //     equality_constraints_simopt_->applyAdjointHessian_12(*Lxs_Rsinv_y1, *dual_state_, *Rsinv_y1, *simulation_variables_, *control_variables_, tol);
        //     y2->axpy(-1.0,*Lxs_Rsinv_y1);
        //     objective_->hessVec_21(*Lxs_Rsinv_y1, *Rsinv_y1, *simulation_variables_, *control_variables_, tol);
        //     y2->axpy(-1.0,*Lxs_Rsinv_y1);
        // }

        //////////// Compute y3 ////////////
        y3->set(*z2);

        const ROL::Ptr< ROL::Vector<Real> > RsTinv_y4 = y4->clone();
        if (use_approximate_preconditioner_) {
            state_constraints_->applyInverseAdjointJacobianPreconditioner_1(*RsTinv_y4, *y4, *simulation_variables_, *control_variables_, tol);
        } else {
            state_constraints_->applyInverseAdjointJacobian_1(*RsTinv_y4, *y4, *simulation_variables_, *control_variables_, tol);
        }
#ifdef REPLACE_INVERSE_WITH_IDENTITY
        RsTinv_y4->set(*y4);
#endif

        //const ROL::Ptr< ROL::Vector<Real> > RxT_RsTinv_y4 = y3->clone();
        const ROL::Ptr< ROL::Vector<Real> > RxT_RsTinv_y4 = control_variables_->clone();
        state_constraints_->applyAdjointJacobian_2(*RxT_RsTinv_y4, *RsTinv_y4, *simulation_variables_, *control_variables_, tol);

        const ROL::Ptr< ROL::Vector<Real> > RxallT_RsTinv_y4 = y3->clone();

        ROL::PartitionedVector<Real> &RxallT_RsTinv_y4_part = cast<ROL::PartitionedVector<Real> &> (*RxallT_RsTinv_y4);

        RxallT_RsTinv_y4_part.zero();
        RxallT_RsTinv_y4_part.get(0)->set(*RxT_RsTinv_y4);


        y3->axpy(-one, *RxallT_RsTinv_y4);

        //////////// Solve for x2 and x4 simultaneously ////////////
        // [ (cx - cs Rsinv Rx)          0              ]    [x2]   =   [y2]
        // [        Lzz          (cx - cs Rsinv Rx)^T   ]    [x4]   =   [y3]
        Teuchos::ParameterList gmres_setting;
        gmres_setting.sublist("General").sublist("Krylov").set("Absolute Tolerance", 1e-15);
        gmres_setting.sublist("General").sublist("Krylov").set("Relative Tolerance", 1e-15);
        gmres_setting.sublist("General").sublist("Krylov").set("Iteration Limit", 300);
        gmres_setting.sublist("General").sublist("Krylov").set("Use Initial Guess", false);
        //gmres_setting.sublist("General").sublist("Krylov").set("Absolute Tolerance", 1e-6);
        //gmres_setting.sublist("General").sublist("Krylov").set("Relative Tolerance", 1e-4);
        //gmres_setting.sublist("General").sublist("Krylov").set("Use Initial Guess", true);
        ROL::Ptr< ROL::Krylov<Real> > krylov = ROL::KrylovFactory<Real>(gmres_setting);
        auto &gmres = cast<ROL::GMRES<Real>&>(*krylov);

        ROL::Ptr<ROL::PartitionedVector<Real>> x2_x4 = ROL::makePtr<ROL::PartitionedVector<Real>>(
                std::vector<ROL::Ptr<ROL::Vector<Real>> >({x2, x4})
            );
        ROL::Ptr<ROL::PartitionedVector<Real>> y2_y3 = ROL::makePtr<ROL::PartitionedVector<Real>>(
                std::vector<ROL::Ptr<ROL::Vector<Real>> >({y2, y3})
            );

        const ROL::Ptr<ROL::Secant<Real> > Lzz = secant_;
        ROL::Ptr<ROL::LinearOperator<Real> > CLzzC_block_operator = ROL::makePtr<CLzzC_block>(
            C, Lzz, bound_constraints_, des_plus_dual_, bounded_constraint_tolerance_, control_variables_,
            objective_, state_constraints_, simulation_variables_, dual_state_, equality_constraints_simopt_, dual_equality_);
        ROL::Ptr<ROL::LinearOperator<Real> > precond_identity = ROL::makePtr<Identity_Preconditioner_FlipVectors>();
        int iter_Krylov_, flag_Krylov_;
        gmres.run(*x2_x4,*CLzzC_block_operator,*y2_y3,*precond_identity,iter_Krylov_,flag_Krylov_);

        //////////// Solve for x1 ////////////
        ROL::Ptr<ROL::Vector<Real>> Rx_x2 = x1->clone();
        state_constraints_->applyJacobian_2(*Rx_x2, *(x2->get(0)), *simulation_variables_, *control_variables_, tol);
        ROL::Ptr<ROL::Vector<Real>> y1_minus_Rx_x2 = y1->clone();
        y1_minus_Rx_x2->set(*y1);
        y1_minus_Rx_x2->axpy(-one, *Rx_x2);
        if (use_approximate_preconditioner_) {
            state_constraints_->applyInverseJacobianPreconditioner_1(*x1, *y1_minus_Rx_x2, *simulation_variables_, *control_variables_, tol);
        } else {
            state_constraints_->applyInverseJacobian_1(*x1, *y1_minus_Rx_x2, *simulation_variables_, *control_variables_, tol);
        }
#ifdef REPLACE_INVERSE_WITH_IDENTITY
        x1->set(*y1_minus_Rx_x2);
#endif

        //////////// Solve for x3 ////////////
        x3->set(*RsTinv_y4);
        for(unsigned int i = 0; i < n_equality_constraints_; ++ i) {
            const ROL::Vector<Real> &x4_dual_equ = *(x4->get(i));
            const ROL::SingletonVector<Real> &x4_dual_equ_singleton = cast<const ROL::SingletonVector<Real>&>(x4_dual_equ);
            const Real x4_dual_equ_val = x4_dual_equ_singleton.getValue();
            x3->axpy(-x4_dual_equ_val, *cs_Rsinv[i]);
        }

        ///// update x2 back to the design variables and slack variables //////
        output_design_control->set(*(x2->get(0)));

        // output.get(0) = output_design
        auto &out_design_parts = cast<ROL::PartitionedVector<Real>&>(*output_design);

        // output.get(0).get(i) = x2.get(i) for slack variables
        for (unsigned int i = 1; i < out_design_parts.numVectors(); ++i) {
            out_design_parts.get(i)->set(*(x2->get(i)));
        }

        //////////// update x4 back to the multipliers ////////////
        // output.get(1) = output_dual_equality
        auto &out_equality_parts = cast<ROL::PartitionedVector<Real>&>(*output_dual_equality);

        // output.get(1).get(i + 1) = x4.get(i) for the extra-constraint multipliers
        for (unsigned int i = 0; i < n_equality_constraints_; ++i) {
            out_equality_parts.get(i + 1)->set(*(x4->get(i)));
        }

        // output.get(2).get(i) = x4.get(n_eq + i) for the bound multipliers
        for (unsigned int i = 0; i < n_vec_dual_inequality; ++i) {
            output_dual_inequality_partitioned.get(i)->set(
                *(x4->get(n_equality_constraints_ + i))
            );
        }
    }

};

} // namespace PHiLiP
#endif
