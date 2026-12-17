#include "ROL_AugmentedLagrangian.hpp"
#include "optimization/full_space_step.hpp"
#include "optimization/kkt_operator.hpp"
#include "optimization/kkt_birosghattas_preconditioners.hpp"

#include "global_counter.hpp"

namespace ROL {

// Constructors:
// It copies the parameters from ROL parameter list and build the two objects every later iteration will reuse.
// 1. Linear search object: LineSearch
// 2. Secant approximationobject: Secant

template <class Real>
FullSpace_BirosGhattas<Real>::
FullSpace_BirosGhattas(
    ROL::ParameterList &parlist,
    const ROL::Ptr<LineSearch<Real> > &lineSearch,
    const ROL::Ptr<Secant<Real> > &secant)
    : Step<Real>()
    , secant_(secant)
    , lineSearch_(lineSearch)
    , parlist_(parlist)
    , pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD)==0)
{
    // Parse parameter list
    ROL::ParameterList& Llist = parlist.sublist("Step").sublist("Line Search");

    // Parse the curvature condition parameter
    econd_ = StringToECurvatureCondition(Llist.sublist("Curvature Condition").get("Type","Strong Wolfe Conditions") );
    
    // Parse the preconditioner parameter
    preconditioner_name_ = parlist.sublist("Full Space").get("Preconditioner","P4");

    // Parse the line search parameter
    if (lineSearch_ == ROL::nullPtr) {
        lineSearchName_ = Llist.sublist("Line-Search Method").get("Type","Backtracking");
        lineSearch_ = LineSearchFactory<Real>(parlist);
    }
    else { // User-defined linesearch provided
        lineSearchName_ = Llist.sublist("Line-Search Method").get("User Defined Line-Search Name",
                                                                  "Unspecified User Defined Line-Search");
    }

    // Parse the secant approximation parameter
    secant_ = SecantFactory<Real>(parlist);
}

// Compute the Lagrangian gradient
// Write the gradient of the Lagrangian with respect to the Full ROL vector (State and Control) into lagrangian_gradient
template <class Real>
void FullSpace_BirosGhattas<Real>::computeLagrangianGradient(
    Vector<Real> &lagrangian_gradient,
    const Vector<Real> &design_variables,
    const Vector<Real> &lagrange_mult,
    const Vector<Real> &objective_gradient,
    Constraint<Real> &equal_constraints) const
{
    /* Apply adjoint of constraint Jacobian to current multiplier. */
    Real tol = std::sqrt(ROL_EPSILON<Real>());

    // Get the flow constraint
    auto &flow_constraint = (dynamic_cast<PHiLiP::FlowConstraints<PHILIP_DIM>&>(equal_constraints));
    const double old_CFL = flow_constraint.flow_CFL_;
    // Lagrangian of the gradient should not be influenced by the constraint regularization (CFL)
    // Otherwise, you when end magnifying the dual variable values since
    // dL/dW = dI/dW + \lambda^T (M/dt + dRdW)
    flow_constraint.flow_CFL_ = 0.0;
    // Apply the adjoint of the constraint Jacobian to the current multiplier
    equal_constraints.applyAdjointJacobian(lagrangian_gradient, lagrange_mult, design_variables, tol);
    flow_constraint.flow_CFL_ = old_CFL;
    // Add the objective gradient to the Lagrangian gradient
    lagrangian_gradient.plus(objective_gradient);
}

// Compute the initial Lagrange multiplier
// Unused. initialize() solves the flow adjoint directly instead.
// template <class Real>
// void FullSpace_BirosGhattas<Real>::computeInitialLagrangeMultiplier(
//     Vector<Real> &lagrange_mult,
//     const Vector<Real> &design_variables,
//     const Vector<Real> &objective_gradient,
//     Constraint<Real> &equal_constraints) const
// {
//     Real one(1);
//
//     /* Form right-hand side of the augmented system. */
//     ROL::Ptr<Vector<Real> > rhs1 = design_variable_cloner_->clone();
//     ROL::Ptr<Vector<Real> > rhs2 = lagrange_variable_cloner_->clone();
//
//     // rhs1 is the negative gradient of the Lagrangian
//     computeLagrangianGradient(*rhs1, design_variables, lagrange_mult, objective_gradient, equal_constraints);
//     rhs1->scale(-one);
//     // rhs2 is zero
//     rhs2->zero();
//
//     /* Declare left-hand side of augmented system. */
//     ROL::Ptr<Vector<Real> > lhs1 = design_variable_cloner_->clone();
//     ROL::Ptr<Vector<Real> > lhs2 = lagrange_variable_cloner_->clone();
//
//     /* Compute linear solver tolerance. */
//     //Real b1norm  = rhs1->norm();
//     Real tol = std::sqrt(ROL_EPSILON<Real>());
//
//     /* Solve augmented system. */
//     const std::vector<Real> augiters = equal_constraints.solveAugmentedSystem(*lhs1, *lhs2, *rhs1, *rhs2, design_variables, tol);
//
//     /* Return updated Lagrange multiplier. */
//     // lhs2 is the multiplier update
//     lagrange_mult.plus(*lhs2);
//
//     // // Evaluate the full gradient wrt u
//     // obj_->gradient_1(*dualstate_,*state_,z,tol);
//     // // Solve adjoint equation
//     // con_->applyInverseAdjointJacobian_1(*adjoint_,*dualstate_,*state_,z,tol);
//     // adjoint_->scale(static_cast<Real>(-one));
//
// }

// Initialization function for no bound constraints
// It initializes the bound constraint object to be deactivated, but since ROL requires a bound constraint object, we pass in a dummy object.
template <class Real>
void FullSpace_BirosGhattas<Real>::initialize(
    Vector<Real> &design_variables,
    const Vector<Real> &gradient,
    Vector<Real> &lagrange_mult,
    const Vector<Real> &equal_constraints_values,
    Objective<Real> &objective,
    Constraint<Real> &equal_constraints,
    AlgorithmState<Real> &algo_state )
{
    BoundConstraint<Real> bound_constraints;
    bound_constraints.deactivate();
    initialize(
        design_variables,
        gradient,
        lagrange_mult,
        equal_constraints_values,
        objective,
        equal_constraints,
        bound_constraints, // new argument
        algo_state);
}

// Initialization function for bound constraints (with bound constraint object deactivated)
// This is the setup that runs once before the first KKT solve.
template <class Real>
void FullSpace_BirosGhattas<Real>::initialize(
    Vector<Real> &design_variables,
    const Vector<Real> &gradient,
    Vector<Real> &lagrange_mult,
    const Vector<Real> &equal_constraints_values,
    Objective<Real> &objective,
    Constraint<Real> &equal_constraints,
    BoundConstraint<Real> &bound_constraints,
    AlgorithmState<Real> &algo_state )
{
    pcout << __PRETTY_FUNCTION__ << std::endl;
    Real tol = ROL_EPSILON<Real>();
    Real zero(0);

    // Initialize the algorithm state
    algo_state.iter  = 0;
    algo_state.nfval = 0; // Number of function evaluations
    algo_state.ncval = 0; // Number of constraint evaluations
    algo_state.ngrad = 0; // Number of gradient evaluations

    ROL::Ptr<StepState<Real> > step_state = Step<Real>::getState();
    design_variable_cloner_ = design_variables.clone();
    design_variable_cloner_ = gradient.clone();
    lagrange_variable_cloner_ = lagrange_mult.clone();
    lagrange_variable_cloner_ = equal_constraints_values.clone();

    lagrange_mult_search_direction_ = lagrange_mult.clone();

    // Initialize state descent direction and gradient storage (only sized here, not initialized)
    step_state->descentVec  = design_variables.clone();
    step_state->gradientVec = gradient.clone();
    step_state->constraintVec = equal_constraints_values.clone();
    step_state->searchSize  = zero;

    // Update objective function, get value, and get gradient
    const bool changed_design_variables = true;
    objective.update(design_variables, changed_design_variables, algo_state.iter);
    // Get the objective value
    algo_state.value = objective.value(design_variables, tol);
    algo_state.nfval++;
    // Get the objective gradient
    objective.gradient(*(step_state->gradientVec), design_variables, tol);
    algo_state.ngrad++;

    // Get the constraint value
    equal_constraints.update(design_variables,true,algo_state.iter);
    equal_constraints.value(*(step_state->constraintVec), design_variables, zero);
    auto &flow_constraint = (dynamic_cast<PHiLiP::FlowConstraints<PHILIP_DIM>&>(equal_constraints));
    algo_state.cnorm = flow_constraint.dg_l2_norm(*((dynamic_cast<const Vector_SimOpt<Real>&>(design_variables)).get_1()),
                                                  *((dynamic_cast<const Vector_SimOpt<Real>&>(design_variables)).get_2()));
    algo_state.ncval++;

    // Compute the initial Lagrange multiplier by solving the flow adjoint directly
    auto &equal_constraints_sim_opt = dynamic_cast<ROL::Constraint_SimOpt<Real>&>(equal_constraints); // Get the flow constraint
    const auto &objective_ctl_gradient = *(dynamic_cast<const Vector_SimOpt<Real>&>(*(step_state->gradientVec)).get_1()); // Get the objective gradient
    const auto &design_variables_sim_opt = dynamic_cast<ROL::Vector_SimOpt<Real>&>(design_variables); // Get the design variables
    const auto &simulation_variables = *(design_variables_sim_opt.get_1()); // Get the simulation variables
    const auto &control_variables    = *(design_variables_sim_opt.get_2()); // Get the control variables
    // Apply the inverse adjoint of the flow constraint Jacobian to the objective gradient
    equal_constraints_sim_opt.applyInverseAdjointJacobian_1(lagrange_mult, objective_ctl_gradient, simulation_variables, control_variables, tol);
    lagrange_mult.scale(-1.0);

    // Compute gradient of Lagrangian at new multiplier guess.
    ROL::Ptr<Vector<Real> > lagrangian_gradient = step_state->gradientVec->clone();
    computeLagrangianGradient(*lagrangian_gradient, design_variables, lagrange_mult, *(step_state->gradientVec), equal_constraints);
    algo_state.gnorm = lagrangian_gradient->norm();
    const auto &lagrangian_gradient_simopt = dynamic_cast<const Vector_SimOpt<Real>&>(*lagrangian_gradient);
    previous_reduced_gradient_ = lagrangian_gradient_simopt.get_2()->clone();
    algo_state.ngrad++;

    // Initialize the search direction norms
    algo_state.snorm = zero;
    search_ctl_norm = 0.0; // Control variable search direction norm
    search_sim_norm = 0.0; // Simulation variable search direction norm
    search_adj_norm = 0.0; // Adjoint variable search direction norm
    n_linesearches = 0; // Number of line searches

    flow_constraint.flow_CFL_ = 10.0/std::pow(algo_state.cnorm, 2.0);

    // Initialize the penalty value and the merit function
    penalty_value_ = 1.0;
    merit_function_ = ROL::makePtr<ROL::AugmentedLagrangian<Real>> (
            makePtrFromRef<Objective<Real>>(objective),
            makePtrFromRef<Constraint<Real>>(equal_constraints),
            lagrange_mult,
            penalty_value_,
            design_variables,
            equal_constraints_values,
            parlist_);

    // Initialize the linesearch
    ROL::Ptr<Vector<Real> > search_direction_dummy = design_variables.clone();
    lineSearch_->initialize(design_variables, *search_direction_dummy, gradient, *merit_function_, bound_constraints);
}

// Compute the augmented Lagrangian penalty value useing Biros and Ghattas 2005, Part II, Equation (2.10)
template <class Real>
Real FullSpace_BirosGhattas<Real>::computeAugmentedLagrangianPenalty(
    const Vector<Real> &search_direction,
    const Vector<Real> &lagrange_mult_search_direction,
    const Vector<Real> &design_variables,
    const Vector<Real> &objective_gradient,
    const Vector<Real> &equal_constraints_values,
    const Vector<Real> &adjoint_jacobian_lagrange,
    Constraint<Real> &equal_constraints,
    const Real offset)
{
    pcout << __PRETTY_FUNCTION__ << std::endl;
    // Biros and Ghattas 2005, Part II
    // Equation (2.10)
    Real penalty = objective_gradient.dot(search_direction);
    penalty += adjoint_jacobian_lagrange.dot(search_direction);
    penalty += equal_constraints_values.dot(lagrange_mult_search_direction);

    const ROL::Ptr<Vector<Real>> jacobian_search_direction = equal_constraints_values.clone();
    Real tol = std::sqrt(ROL_EPSILON<Real>());
    equal_constraints.applyJacobian(*jacobian_search_direction, search_direction, design_variables, tol);

    Real denom = jacobian_search_direction->dot(equal_constraints_values);

    penalty /= denom;

    // Note that the offset is not on the fraction as in the paper.
    // The penalty term should always be positive and towards infinity.
    // It is a mistake from the paper since the numerator and denominator can be
    // small and negative. Therefore, the positive offset on a small negative
    // numerator with a small negative denominator might result in a large negative
    // penalty value.
    // if (penalty > 0.0) {
    //     penalty += offset;
    // } else {
    //     penalty = 1.0;
    // }
    penalty += offset;

    return penalty;
}

// Solve the linear system with deal.ii fgmres solver
template <class Real>
template<typename MatrixType, typename VectorType, typename PreconditionerType>
std::vector<double> FullSpace_BirosGhattas<Real>::solve_linear (
    MatrixType &matrix_A,
    VectorType &right_hand_side,
    VectorType &solution,
    PreconditionerType &preconditioner)
{
    // Print the KKT operator and the preconditioned KKT operator (only works with 1 process)
    const bool print_kkt_operator = false;
    const bool print_precond_kkt_operator = false;
    if (print_kkt_operator) {
        matrix_A.print(right_hand_side);
    }

    if (print_precond_kkt_operator) {
       const int do_full_matrix = (1 == dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD));
       pcout << "do_full_matrix: " << do_full_matrix << std::endl;
       if (do_full_matrix) {
           dealiiSolverVectorWrappingROL<Real> column_of_kkt_operator, column_of_precond_kkt_operator;
           column_of_kkt_operator.reinit(right_hand_side);
           column_of_precond_kkt_operator.reinit(right_hand_side);
           dealii::FullMatrix<double> fullA(right_hand_side.size());
           for (int i = 0; i < right_hand_side.size(); ++i) {
               pcout << "COLUMN NUMBER: " << i+1 << " OUT OF " << right_hand_side.size() << std::endl;
               auto basis = right_hand_side.basis(i);
               MPI_Barrier(MPI_COMM_WORLD);
               {
                   matrix_A.vmult(column_of_kkt_operator,*basis);
                   preconditioner.vmult(column_of_precond_kkt_operator,column_of_kkt_operator);
               }
               if (do_full_matrix) {
                   for (int j = 0; j < right_hand_side.size(); ++j) {
                       fullA[j][i] = column_of_precond_kkt_operator[j];
                   }
               }
           }
           pcout<<"Dense matrix:"<<std::endl;
           fullA.print_formatted(std::cout, 14, true, 10, "0", 1., 0.);
           std::abort();
       }
    }

    // Define the solver types
    enum Solver_types { gmres, fgmres };
    const double rhs_norm = right_hand_side.l2_norm();
    const double tolerance = std::min(1e-4, std::max(1e-6 * rhs_norm, 1e-11));

    // Initialize the solver control (max iterations, tolerance, print history, print status)
    dealii::SolverControl solver_control(2000, tolerance, true, true);
    solver_control.enable_history_data();

    // Initialize the maximum number of temporary vectors
    const unsigned int max_n_tmp_vectors = 1000;
    Solver_types solver_type = fgmres;
    switch(solver_type) {
        case gmres: {
            const bool     right_preconditioning = true; // Right preconditioning is used
            const bool     use_default_residual = true; // Use the default residual
            const bool     force_re_orthogonalization = false; // Do not force re-orthogonalization
            typedef typename dealii::SolverGMRES<VectorType>::AdditionalData AddiData_GMRES;
            AddiData_GMRES add_data_gmres( max_n_tmp_vectors, right_preconditioning, use_default_residual, force_re_orthogonalization);
            dealii::SolverGMRES<VectorType> solver_gmres(solver_control, add_data_gmres);
            solution = right_hand_side;
            try {
                solver_gmres.solve(matrix_A, solution, right_hand_side, preconditioner);
            } catch(...) {
            }
            break;
        }
        case fgmres: {
            typedef typename dealii::SolverFGMRES<VectorType>::AdditionalData AddiData_FGMRES;
            AddiData_FGMRES add_data_fgmres( max_n_tmp_vectors );
            dealii::SolverFGMRES<VectorType> solver_fgmres(solver_control, add_data_fgmres);
            try {
                solver_fgmres.solve(matrix_A, solution, right_hand_side, preconditioner);
            } catch(...) {
                solution = right_hand_side;
            }
            break;
        }
        default: break;
    }
    return solver_control.get_history_data();
}

// Build the Newton step for the equality-constrainted promblem and solves it with the deal.ii fgmres solver
template <class Real>
std::vector<Real> FullSpace_BirosGhattas<Real>::solve_KKT_system(
    Vector<Real> &search_direction,
    Vector<Real> &lag_search_direction,
    const Vector<Real> &design_variables,
    const Vector<Real> &lagrange_mult,
    Objective<Real> &objective,
    Constraint<Real> &equal_constraints)
{
    Real tol = std::sqrt(ROL_EPSILON<Real>());
    const Real one = 1.0;

    // Get the objective gradient Math: dJ/dW
    ROL::Ptr<Vector<Real> > objective_gradient = design_variable_cloner_->clone();
    objective.gradient(*objective_gradient, design_variables, tol);

    // Build the right-hand side of the augmented system 
    ROL::Ptr<Vector<Real> > rhs1 = design_variable_cloner_->clone(); // Math: -dL/dW
    ROL::Ptr<Vector<Real> > rhs2 = lagrange_variable_cloner_->clone(); // Math: -R
    computeLagrangianGradient(*rhs1, design_variables, lagrange_mult, *objective_gradient, equal_constraints);
    rhs1->scale(-one);
    equal_constraints.value(*rhs2, design_variables, tol);
    rhs2->scale(-one);

    // Build the left-hand side of the augmented system
    ROL::Ptr<Vector<Real> > lhs1 = rhs1->clone();
    ROL::Ptr<Vector<Real> > lhs2 = rhs2->clone();

    // Combine the left-hand side and the right-hand side into a single vector
    ROL::Vector_SimOpt lhs_rol(lhs1, lhs2);
    ROL::Vector_SimOpt rhs_rol(rhs1, rhs2);

    // Build the KKT operator
    KKT_Operator kkt_operator(
        makePtrFromRef<Objective<Real>>(objective),
        makePtrFromRef<Constraint<Real>>(equal_constraints),
        makePtrFromRef<const Vector<Real>>(design_variables),
        makePtrFromRef<const Vector<Real>>(lagrange_mult));

    // Build the KKT preconditioner
    std::shared_ptr<BirosGhattasPreconditioner<Real>> kkt_precond =
        BirosGhattasPreconditionerFactory<Real>::create_KKT_preconditioner( parlist_,
                                   objective,
                                   equal_constraints,
                                   design_variables,
                                   lagrange_mult,
                                   secant_);

    // Wrap the left-hand side and the right-hand side into deal.ii vectors
    dealiiSolverVectorWrappingROL<double> lhs(makePtrFromRef(lhs_rol));
    dealiiSolverVectorWrappingROL<double> rhs(makePtrFromRef(rhs_rol));

    // Solve the linear system with the deal.ii fgmres solver
    std::vector<double> linear_residuals = solve_linear (kkt_operator, rhs, lhs, *kkt_precond);
    pcout << "Solving the KKT system took "
        << linear_residuals.size() << " iterations "
        << " to achieve a residual of " << linear_residuals.back() << std::endl;

    // Set the search direction and the Lagrange multiplier search direction
    search_direction.set(*(lhs_rol.get_1()));
    lag_search_direction.set(*(lhs_rol.get_2()));

    return linear_residuals;
}

// Compute the Newton step and do linesearch for the equality-constrainted promblem
template <class Real>
void FullSpace_BirosGhattas<Real>::compute(
    Vector<Real> &search_direction,
    const Vector<Real> &design_variables,
    const Vector<Real> &lagrange_mult,
    Objective<Real> &objective,
    Constraint<Real> &equal_constraints,
    AlgorithmState<Real> &algo_state )
{
    BoundConstraint<Real> bound_constraints;
    bound_constraints.deactivate();
    compute( search_direction, design_variables, lagrange_mult, objective, equal_constraints, bound_constraints, algo_state );
}

// Compute the Newton step and do linesearch for the equality-constrainted promblem with bound constraints(deactivated)
template <class Real>
void FullSpace_BirosGhattas<Real>::compute(
    Vector<Real> &search_direction,
    const Vector<Real> &design_variables,
    const Vector<Real> &lagrange_mult,
    Objective<Real> &objective,
    Constraint<Real> &equal_constraints,
    BoundConstraint<Real> &bound_constraints,
    AlgorithmState<Real> &algo_state )
{
    pcout << __PRETTY_FUNCTION__ << std::endl;
    ROL::Ptr<StepState<Real> > step_state = Step<Real>::getState();

    Real tol = std::sqrt(ROL_EPSILON<Real>());

    // Get the objective gradient Math: dJ/dx
    ROL::Ptr<Vector<Real> > objective_gradient = design_variable_cloner_->clone();
    objective.gradient(*objective_gradient, design_variables, tol);

    // Get the adjoint of the constraint Jacobian with respect to the Lagrange multiplier Math: (dR/dx)^T * \lambda
    ROL::Ptr<Vector<Real> > adjoint_jacobian_lagrange = design_variable_cloner_->clone();
    equal_constraints.applyAdjointJacobian(*adjoint_jacobian_lagrange, lagrange_mult, design_variables, tol);

    // Build the left-hand side of the KKT system
    ROL::Ptr<Vector<Real> > lhs1 = design_variable_cloner_->clone();
    ROL::Ptr<Vector<Real> > lhs2 = lagrange_variable_cloner_->clone();

    pcout
        << "Startingto solve KKT system..."
        << std::endl;

    // Solve the KKT system with the deal.ii fgmres solver
    const std::vector<Real> kkt_iters = solve_KKT_system(*lhs1, *lhs2, design_variables, lagrange_mult, objective, equal_constraints);

    // Set the number of iterations for the KKT system
    step_state->SPiter = kkt_iters.size();
    pcout << "Finished solving KKT system..." << std::endl;

    search_direction.set(*lhs1);
    lagrange_mult_search_direction_->set(*lhs2);

    // penalty_value_ = computeAugmentedLagrangianPenalty(
    //     search_direction,
    //     *lagrange_mult_search_direction_,
    //     design_variables,
    //     *objective_gradient,
    //     *(step_state->constraintVec),
    //     *adjoint_jacobian_lagrange,
    //     equal_constraints,
    //     penalty_offset);

    // Lagrangian gradient at the current design and multiplier. Used for the penalty.
    ROL::Ptr<Vector<Real> > lagrangian_gradient = step_state->gradientVec->clone();
    computeLagrangianGradient(*lagrangian_gradient, design_variables, lagrange_mult, *objective_gradient, equal_constraints);

    // Calculate the initial augmented Lagrangian penalty value
    const auto reduced_gradient = (dynamic_cast<Vector_SimOpt<Real>&>(*lagrangian_gradient)).get_2();
    penalty_value_ = std::max(1e-2/lagrangian_gradient->norm(), 1.0);
    pcout
        << "Finished computeAugmentedLagrangianPenalty..."
        << std::endl;

    // Initialize the merit function
    AugmentedLagrangian<Real> &augLag = dynamic_cast<AugmentedLagrangian<Real>&>(*merit_function_);

    // Initialize the line search 
    step_state->nfval = 0;
    step_state->ngrad = 0;
    Real merit_function_value = 0.0;
    bool linesearch_success = false;
    int n_searches = 0;

    // Perform the line search
    while (!linesearch_success) {
        // Reset the merit function
        augLag.reset(lagrange_mult, penalty_value_);
        // Update the merit function
        const bool changed_design_variables = true;
        merit_function_->update(design_variables, changed_design_variables, algo_state.iter);
        // Compute the merit function gradient
        ROL::Ptr<Vector<Real> > merit_function_gradient = design_variable_cloner_->clone();
        merit_function_->gradient( *merit_function_gradient, design_variables, tol );
        // Do the directional derivative of the merit function with respect to the search direction, this is how much the merit function changes in the search direction
        Real directional_derivative_step = merit_function_gradient->dot(search_direction);
        // Add the multiplier-direction contribution to the joint primal-dual directional derivative of the merit function.
        directional_derivative_step += step_state->constraintVec->dot(*lagrange_mult_search_direction_);
        pcout
            << "Penalty value: " << penalty_value_
            << "Directional_derivative_step (Should be negative for descent direction)"
            << directional_derivative_step
            << std::endl;

        // Compute the merit function value
        merit_function_value = merit_function_->value(design_variables, tol );
        pcout
            << "Performing line search..."
            << " Initial merit function value = " << merit_function_value
            << std::endl;
        // Set the data for the line search
        // lineSearch_->setData(algo_state.gnorm,*merit_function_gradient);

        // Run the line search
        n_linesearches = 0;
        lineSearch_->run(step_state->searchSize,
                         merit_function_value,
                         n_linesearches,
                         step_state->ngrad,
                         directional_derivative_step,
                         search_direction,
                         design_variables,
                         *merit_function_,
                         bound_constraints);
        step_state->nfval += n_linesearches;
        
        // Check if the line search was successful
        const int max_line_searches = parlist_.sublist("Step").sublist("Line Search").get("Function Evaluation Limit",20);
        if (n_linesearches < max_line_searches) {
            linesearch_success = true;
            pcout
                << "End of line search... searchSize is..."
                << step_state->searchSize
                << " and number of function evaluations: "
                << step_state->nfval
                << " and n_linesearches: "
                << n_linesearches
                << " Max linesearches : " << max_line_searches
                << " Final merit function value = " << merit_function_value
                << std::endl;
        } else {
            // If the line search was not successful, reduce the penalty value
            n_searches++;
            Real penalty_reduction = 0.1;
            pcout
                << " Max linesearches achieved: " << max_line_searches
                << " Current merit_function_value value = " << merit_function_value
                << " Reducing penalty value from " << penalty_value_
                << " to " << penalty_value_ * penalty_reduction
                << std::endl;
            penalty_value_ = penalty_value_ * penalty_reduction;

            // If the line search was not successful more than once, search in the other direction
            if (n_searches > 1) {
                pcout << " Linesearch failed, searching other direction " << std::endl;
                search_direction.scale(-1.0);
                penalty_value_ = std::max(1e-0/reduced_gradient->norm(), 1.0);
            }
            // If the line search was not successful more than twice, abort the optimization
            if (n_searches > 2) {
                pcout << " Linesearch failed in other direction... ending " << std::endl;
                std::abort();
            }
        }
        //lineSearch_->setMaxitUpdate(step_state->searchSize, merit_function_value, fold);
    }

    pcout
        << "End of line search... searchSize is..."
        << step_state->searchSize
        << " and number of function evaluations: "
        << step_state->nfval
        << " Final merit function value = " << merit_function_value
        << std::endl;

    // Compute scaled descent direction
    lagrange_mult_search_direction_->scale(step_state->searchSize);
    search_direction.scale(step_state->searchSize);
    // if ( bound_constraints.isActivated() ) {
    //     search_direction.plus(design_variables);
    //     bound_constraints.project(search_direction);
    //     search_direction.axpy(static_cast<Real>(-1),design_variables);
    // }
    pcout
        << "End of compute..."
        << std::endl;

}

// Update the design variables and the Lagrange multiplier 
template <class Real>
void FullSpace_BirosGhattas<Real>::update(
    Vector<Real> &design_variables,
    Vector<Real> &lagrange_mult,
    const Vector<Real> &search_direction,
    Objective<Real> &objective,
    Constraint<Real> &equal_constraints,
    AlgorithmState<Real> &algo_state )
{
    pcout << __PRETTY_FUNCTION__ << std::endl;
    BoundConstraint<Real> bound_constraints;
    bound_constraints.deactivate();
    update( design_variables, lagrange_mult, search_direction, objective, equal_constraints, bound_constraints, algo_state );
}

// Update the design variables and the Lagrange multiplier with bound constraints(deactivated)
template <class Real>
void FullSpace_BirosGhattas<Real>::update(
    Vector<Real> &design_variables,
    Vector<Real> &lagrange_mult,
    const Vector<Real> &search_direction,
    Objective<Real> &objective,
    Constraint<Real> &equal_constraints,
    BoundConstraint< Real > &bound_constraints,
    AlgorithmState<Real> &algo_state )
{
    pcout << __PRETTY_FUNCTION__ << std::endl;
    Real tol = std::sqrt(ROL_EPSILON<Real>());
    (void) bound_constraints;

    // Update the design variables and the Lagrange multiplier
    design_variables.plus(search_direction);
    lagrange_mult.plus(*lagrange_mult_search_direction_);

    // Update StepState
    ROL::Ptr<StepState<Real> > step_state = Step<Real>::getState();
    step_state->descentVec  = design_variables.clone();

    // Compute the objective gradient and the constraint values
    objective.gradient(*(step_state->gradientVec), design_variables, tol); 
    equal_constraints.value(*(step_state->constraintVec), design_variables, tol);

    // Compute the Lagrangian gradient
    ROL::Ptr<Vector<Real> > lagrangian_gradient = step_state->gradientVec->clone();
    computeLagrangianGradient(*lagrangian_gradient, design_variables, lagrange_mult, *(step_state->gradientVec), equal_constraints);

    // Update the number of function evaluations and the number of gradient evaluations
    algo_state.nfval += step_state->nfval;
    algo_state.ngrad += step_state->ngrad;

    // Update the objective value and the norm of the Lagrangian gradient
    algo_state.value = objective.value(design_variables, tol); // Math: J(x)
    algo_state.gnorm = lagrangian_gradient->norm(); // Math: ||grad L(x, \lambda)||

    // Update the norm of the search direction
    search_sim_norm = ((dynamic_cast<const Vector_SimOpt<Real>&>(search_direction)).get_1())->norm();
    search_ctl_norm = ((dynamic_cast<const Vector_SimOpt<Real>&>(search_direction)).get_2())->norm();
    search_adj_norm = lagrange_mult_search_direction_->norm();

    // Update the norm of the search direction
    algo_state.snorm = std::pow(search_sim_norm,2) +
                       std::pow(search_ctl_norm,2) +
                       std::pow(search_adj_norm,2);
    algo_state.snorm = std::sqrt(algo_state.snorm);

    // Update the norm of the constraint values
    auto &flow_constraint = (dynamic_cast<PHiLiP::FlowConstraints<PHILIP_DIM>&>(equal_constraints));
    algo_state.cnorm = flow_constraint.dg_l2_norm(*((dynamic_cast<const Vector_SimOpt<Real>&>(design_variables)).get_1()),
                                                  *((dynamic_cast<const Vector_SimOpt<Real>&>(design_variables)).get_2()));

    // Update the flow constraint CFL number
    flow_constraint.flow_CFL_ = -10000*std::max(1.0, 1.0/std::pow(algo_state.cnorm, 2.00));
    //flow_constraint.flow_CFL_ = 1.0/std::pow(algo_state.cnorm, 0.5);
    //flow_constraint.flow_CFL_ = 10 + 1.0/std::pow(algo_state.cnorm, 2.0);
    //flow_constraint.flow_CFL_ = 1.0/std::pow(algo_state.cnorm, 2.0);
    //flow_constraint.flow_CFL_ = 0.0;
    //flow_constraint.flow_CFL_ = 1e-6;

    // Update the design variables and the Lagrange multiplier
    algo_state.iterateVec->set(design_variables);
    algo_state.lagmultVec->set(lagrange_mult);
    algo_state.iter++;

    // Update the reduced gradient for BFGS update
    const auto current_reduced_gradient = (dynamic_cast<Vector_SimOpt<Real>&>(*lagrangian_gradient)).get_2();
    const auto control_search_direction = (dynamic_cast<const Vector_SimOpt<Real>&>(search_direction)).get_2();
    const double search_norm = control_search_direction->norm();
    
    // Updates if (search.dot(gradDiff) > ROL_EPSILON<Real>()*snorm*snorm) {
    const double modified_search_norm = std::sqrt(std::pow(search_norm,2) * 1e-8 / ROL_EPSILON<Real>());

    // Update the reduced gradient for BFGS update if the line search was successful less than 3 times
    if (n_linesearches <= 3) {
        secant_->updateStorage(design_variables, *current_reduced_gradient, *previous_reduced_gradient_, *control_search_direction, modified_search_norm, algo_state.iter+1);
    }
    previous_reduced_gradient_ = current_reduced_gradient;

    // Print the optimization state
    MPI_Barrier(MPI_COMM_WORLD);
    if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0) {
        pcout
        << " algo_state.iter: "  <<   algo_state.iter << std::endl
        << " penalty_value_: "<< penalty_value_ << std::endl
        << " step_state->searchSize: " << step_state->searchSize << std::endl
        << " algo_state.value: "  <<   algo_state.value << std::endl
        << " algo_state.gnorm: "  <<   algo_state.gnorm << std::endl
        << " algo_state.cnorm: "  <<   algo_state.cnorm << std::endl
        << " algo_state.snorm: "  <<   algo_state.snorm << std::endl
        << " n_vmult_total: "  <<   n_vmult << std::endl
        << "  dRdW_form " << dRdW_form << std::endl
        << "  dRdW_mult " << dRdW_mult << std::endl
        << "  dRdX_mult " << dRdX_mult << std::endl
        << "  d2R_mult  " << d2R_mult  << std::endl
        ;
    }
    MPI_Barrier(MPI_COMM_WORLD);
}


// Print the header of the optimization state
template <class Real>
std::string FullSpace_BirosGhattas<Real>::printHeader( void ) const
{
  //head.erase(std::remove(head.end()-3,head.end(),'\n'), head.end());
  std::stringstream hist;
  // hist.write(head.c_str(),head.length());
  // hist << std::setw(18) << std::left << "ls_#fval";
  // hist << std::setw(18) << std::left << "ls_#grad";
  hist << std::setw(18) << std::left << "Iteration";
  hist << std::setw(18) << std::left << "Func. val.";
  hist << std::setw(18) << std::left << "||Lagr. grad.||";
  hist << std::setw(18) << std::left << "||Constraint||";
  hist << std::setw(18) << std::left << "||Search dir||";
  hist << std::setw(18) << std::left << "search_ctl_norm";
  hist << std::setw(18) << std::left << "search_sim_norm";
  hist << std::setw(18) << std::left << "search_adj_norm";
  hist << std::setw(18) << std::left << "n_kkt_iter";
  hist << std::setw(18) << std::left << "n_linesearches";
  hist << std::setw(18) << std::left << "n_grad";
  hist << std::setw(18) << std::left << "n_vmult";
  hist << std::setw(18) << std::left << "dRdW_form";
  hist << std::setw(18) << std::left << "dRdW_mult";
  hist << std::setw(18) << std::left << "dRdX_mult";
  hist << std::setw(18) << std::left << "d2R_mult";
  hist << "\n";
  return hist.str();
}

// Print the name of the optimization method
template <class Real>
std::string FullSpace_BirosGhattas<Real>::printName( void ) const
{
  std::stringstream hist;
  //hist << name;
  hist << "********************************************************" << std::endl;
  hist << "Biros and Ghattas Full-space method...";
  hist << "with " + preconditioner_name_ + " preconditioner" << std::endl;
  const auto &design_variable_simopt = dynamic_cast<const Vector_SimOpt<Real>&>(*design_variable_cloner_);
  hist << "Using "
      << design_variable_cloner_->dimension() << " design variables: "
      << design_variable_simopt.get_1()->dimension() << " simulation variables and "
      << design_variable_simopt.get_2()->dimension() << " control variables."
      << std::endl;

  hist << "Line Search: " << lineSearchName_;
  hist << " satisfying " << ECurvatureConditionToString(econd_) << "\n";
  hist << "********************************************************" << std::endl;
  return hist.str();
}

// Print the optimization state
template <class Real>
std::string FullSpace_BirosGhattas<Real>::print( AlgorithmState<Real> & algo_state, bool print_header) const
{
  const ROL::Ptr<const StepState<Real> > step_state = Step<Real>::getStepState();
  // desc.erase(std::remove(desc.end()-3,desc.end(),'\n'), desc.end());
  // size_t pos = desc.find(name);
  // if ( pos != std::string::npos ) {
  //   desc.erase(pos, name.length());
  // }

  std::stringstream hist;
  if ( algo_state.iter == 0 ) {
    hist << printName();
  }
  (void) print_header;
  if ( algo_state.iter == 0 ) {
  //if ( print_header ) {
    hist << printHeader();
  }
  // Iteration 0 is the starting point (after initialize(), before any step):
  // J, ||grad L|| and ||R|| are meaningful; step/KKT-related columns are zero.
  const bool is_initial = (algo_state.iter == 0);
  hist << std::setw(18) << std::left << algo_state.iter;
  hist << std::setw(18) << std::left << algo_state.value;
  hist << std::setw(18) << std::left << algo_state.gnorm;
  hist << std::setw(18) << std::left << algo_state.cnorm;
  hist << std::setw(18) << std::left << (is_initial ? 0.0 : algo_state.snorm);
  hist << std::setw(18) << std::left << (is_initial ? 0.0 : search_ctl_norm);
  hist << std::setw(18) << std::left << (is_initial ? 0.0 : search_sim_norm);
  hist << std::setw(18) << std::left << (is_initial ? 0.0 : search_adj_norm);
  hist << std::setw(18) << std::left << (is_initial ? 0 : step_state->SPiter);
  hist << std::setw(18) << std::left << (is_initial ? 0 : step_state->nfval);
  hist << std::setw(18) << std::left << (is_initial ? 0 : step_state->ngrad);
  hist << std::setw(18) << std::left << n_vmult;
  hist << std::setw(18) << std::left << dRdW_form;
  hist << std::setw(18) << std::left << dRdW_mult;
  hist << std::setw(18) << std::left << dRdX_mult;
  hist << std::setw(18) << std::left << d2R_mult;
  hist << std::endl;
  return hist.str();
}

template class FullSpace_BirosGhattas<double>;

} // ROL namespace

