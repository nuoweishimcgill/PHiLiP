#include "optimization/flow_constraints.hpp"
#include "mesh/meshmover_linear_elasticity.hpp"

#include "rol_to_dealii_vector.hpp"

#include "ode_solver/ode_solver_factory.h"

#include <Epetra_RowMatrixTransposer.h>

#include "Ifpack.h"

#include "global_counter.hpp"

// FlowConstraints overrides the block functions that need the PHiLiP residual:
// applyJacobian_1/_2, applyAdjointJacobian_1/_2, and applyAdjointHessian_11/_12/_21/_22.
// ROL keeps the functions that only combine those pieces. applyJacobian and
// applyAdjointHessian are not overridden. applyAdjointHessian still lives in
// ROL_Constraint_SimOpt.hpp and calls the four Hessian blocks; those calls hit
// the FlowConstraints versions. applyJacobian and applyAdjointJacobian split the
// design vector in the base class, and the _1 and _2 overrides do the products.

namespace {
    const int IS_VERBOSE = 0;
    enum class SolverType { ILU, ILUT };
    const SolverType solverType = SolverType::ILUT;
}
namespace PHiLiP {

std::string get_restart_filename_without_extension(const int restart_index_input) {
    // returns the restart file index as a string with appropriate padding
    std::string restart_index_string = std::to_string(restart_index_input);
    const unsigned int length_of_index_with_padding = 5;
    const int number_of_zeros = length_of_index_with_padding - restart_index_string.length();
    restart_index_string.insert(0, number_of_zeros, '0');

    const std::string prefix = "restart-";
    const std::string restart_filename_without_extension = prefix+restart_index_string;

    return restart_filename_without_extension;
}

template <int dim>
void output_restart_files(
    const DGBase<dim,double> &dg, 
    const int current_restart_index)
{
    std::cout << "  ... Writing restart files ... " << std::endl;
    const std::string restart_filename_without_extension = get_restart_filename_without_extension(current_restart_index);

    // solution files
    dealii::parallel::distributed::SolutionTransfer<dim, dealii::LinearAlgebra::distributed::Vector<double>, dealii::DoFHandler<dim>> solution_transfer(dg.dof_handler);
    solution_transfer.prepare_for_serialization(dg.solution);
    if constexpr (dim!=1) {
        dg.triangulation->save(std::string("./") + restart_filename_without_extension);
    }
}

// Constructor
template<int dim>
FlowConstraints<dim>
::FlowConstraints(std::shared_ptr<DGBase<dim,double>> &_dg, // Pointer to the DG base
                 const FreeFormDeformation<dim> &_ffd, // Pointer to the FFD
                 std::vector< std::pair< unsigned int, unsigned int > > &_ffd_design_variables_indices_dim, // Indices of the FFD design variables
                 dealii::TrilinosWrappers::SparseMatrix *precomputed_dXvdXp) // Precomputed Jacobian of the volume node sensitivities w.\ r.\ t.\ the FFD design variables
    : mpi_rank(dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD))
    , i_print(mpi_rank==-1)
    , dg(_dg)
    , ffd(_ffd)
    , ffd_design_variables_indices_dim(_ffd_design_variables_indices_dim)
    , jacobian_prec(nullptr)
    , adjoint_jacobian_prec(nullptr)
{
    flow_CFL_ = 0.0; // Initial flow constraint CFL number

    // Initialize the FFD design variables and the ghost indices
    const unsigned int n_design_variables = ffd_design_variables_indices_dim.size(); // Number of FFD design variables
    const dealii::IndexSet row_part = dealii::Utilities::MPI::create_evenly_distributed_partitioning(MPI_COMM_WORLD,n_design_variables);
    dealii::IndexSet ghost_row_part(n_design_variables); // Ghost indices of the FFD design variables
    ghost_row_part.add_range(0,n_design_variables);
    ffd_des_var.reinit(row_part, ghost_row_part, MPI_COMM_WORLD); // Allocate the FFD design variables
    ffd.get_design_variables(ffd_design_variables_indices_dim, ffd_des_var); // Copy the FFD design variables to the FFD design variables vector
    initial_ffd_des_var = ffd_des_var; // Copy the FFD design variables to the initial FFD design variables
    initial_ffd_des_var.update_ghost_values(); // Update the ghost values of the initial FFD design variables

    // Fill the dXvXp 
    if (precomputed_dXvdXp) {
        if (precomputed_dXvdXp->m() == dg->high_order_grid->volume_nodes.size() && precomputed_dXvdXp->n() == n_design_variables) {
            dXvdXp.copy_from(*precomputed_dXvdXp);
        }
    } else {
        ffd.get_dXvdXp ( *(dg->high_order_grid), ffd_design_variables_indices_dim, dXvdXp);
    }

    // Initialize the linear solver parameters
    dealii::ParameterHandler parameter_handler; // Parameter handler for the linear solver parameters
    Parameters::LinearSolverParam::declare_parameters (parameter_handler);
    this->linear_solver_param.parse_parameters (parameter_handler); // Parse the linear solver parameters
    this->linear_solver_param.max_iterations = 1000;
    this->linear_solver_param.restart_number = 200;
    this->linear_solver_param.linear_residual = 1e-17;
    this->linear_solver_param.ilut_fill = 50;
    this->linear_solver_param.ilut_drop = 0.0;//1e-8;
    this->linear_solver_param.ilut_atol = 1e-4;
    this->linear_solver_param.ilut_rtol = 1.0+1e-3;
    this->linear_solver_param.linear_solver_output = dg->all_parameters->linear_solver_param.linear_solver_output;
    this->linear_solver_param.linear_solver_type = Parameters::LinearSolverParam::LinearSolverEnum::gmres;
}

// Destructor
template<int dim>
FlowConstraints<dim>::~FlowConstraints()
{
    destroy_JacobianPreconditioner_1();
    destroy_AdjointJacobianPreconditioner_1();
}

// Update the simulation variables
template<int dim>
void FlowConstraints<dim>
::update_1( const ROL::Vector<double>& des_var_sim, bool flag, int iter )
{
    (void) flag; (void) iter;
    dg->solution = ROL_vector_to_dealii_vector_reference(des_var_sim);
    dg->solution.update_ghost_values();
}

// Update the control variables
template<int dim>
void FlowConstraints<dim>
::update_2( const ROL::Vector<double>& des_var_ctl, bool flag, int iter )
{
    (void) flag; (void) iter;
    ffd_des_var =  ROL_vector_to_dealii_vector_reference(des_var_ctl); // Convert the ROL vector to the dealii vector
    auto current_ffd_des_var = ffd_des_var; // Copy the updated FFD design variables to the current FFD design variables
    ffd.get_design_variables(ffd_design_variables_indices_dim, current_ffd_des_var); // Overwrite the updated FFD design variables with the current FFD design variables

    auto diff = ffd_des_var;
    diff -= current_ffd_des_var;
    const double l2_norm = diff.l2_norm();

    if (l2_norm != 0.0) {

        ffd.set_design_variables( ffd_design_variables_indices_dim, ffd_des_var); // Set the FFD design variables to the updated FFD design variables
 
        auto dXp = ffd_des_var;
        dXp -= initial_ffd_des_var;
        dXp.update_ghost_values();
        auto dXv = dg->high_order_grid->volume_nodes;
        dXvdXp.vmult(dXv, dXp);// Multiply the dXvdXp matrix by the dXp vector to get the dXv vector
        dg->high_order_grid->volume_nodes = dg->high_order_grid->initial_volume_nodes; // Reset the volume nodes to the initial volume nodes
        dg->high_order_grid->volume_nodes += dXv; // Add the dXv vector to the initial volume nodes to get the updated volume nodes
        dg->high_order_grid->ensure_conforming_mesh(); // Ensure the mesh is conforming
        dg->high_order_grid->volume_nodes.update_ghost_values();

        // dg->output_results_vtk(iupdate);
        // ffd.output_ffd_vtu(iupdate);
        // output_restart_files(*dg, iupdate);
        iupdate++;
    }
}

// For a new shape, move the mesh and, if the shape changed, solve the steady flow by
// ramping the polynomial degree from 0 to the current degree. If the residual is small
// enough, return that flow and residual. Otherwise leave the caller's flow unchanged.
template<int dim>
void FlowConstraints<dim>
::solve(
    ROL::Vector<double>& constraint_values,
    ROL::Vector<double>& des_var_sim,
    const ROL::Vector<double>& des_var_ctl,
    double& tol
    )
{
    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;
    update_2(des_var_ctl); // Update the control variables

    // Create the ODE solver
    std::shared_ptr<ODE::ODESolverBase<dim, double>> ode_solver_1 = ODE::ODESolverFactory<dim, double>::create_ODESolver(dg);
    bool same_as_previous = false;

    // Calculate the difference between the previous and current control variables
    if (previous_des_var_ctl.is_null()) {
        previous_des_var_ctl = des_var_ctl.clone();
        previous_des_var_ctl->zero();
    }
    auto temp = previous_des_var_ctl->clone();
    temp->set(*previous_des_var_ctl);
    temp->axpy(-1.0, des_var_ctl);
    double diff_ctl = temp->norm();

    // Ramping runs only when the FFD controls changed. The flow-state difference is not used.
    same_as_previous = (diff_ctl == 0.0);

    // Assemble the residual
    try {
        if (!same_as_previous) {
            ode_solver_1->initialize_steady_polynomial_ramping (dg->max_degree); // Initialize the steady polynomial ramping and solve the steady state solution
         } 
        dg->assemble_residual();
    } catch(const PHiLiP::ExcInconsistentNormals& e) {
        tol = 1e99;
    }

    auto &constraint = ROL_vector_to_dealii_vector_reference(constraint_values);
    tol = dg->get_residual_l2norm();

    // Check if the residual is greater than the tolerance and return if it is
    if (tol > dg->all_parameters->ode_solver_param.nonlinear_steady_residual_tolerance) {
        previous_des_var_sim = des_var_sim.clone();
        previous_des_var_sim->set(des_var_sim);
        previous_des_var_ctl = des_var_ctl.clone();
        previous_des_var_ctl->set(des_var_ctl);
        return;
    }

    // if the residual is less than the tolerance, update the previous simulation variables and control variables
    constraint = dg->right_hand_side; // Update the constraint vector
    auto &des_var_sim_v = ROL_vector_to_dealii_vector_reference(des_var_sim); // Update the simulation variables
    des_var_sim_v = dg->solution; // Update the simulation variables

    previous_des_var_sim = des_var_sim.clone(); // Update the previous simulation variables
    previous_des_var_sim->set(des_var_sim); // Update the previous simulation variables
    previous_des_var_ctl = des_var_ctl.clone(); // Update the previous control variables
    previous_des_var_ctl->set(des_var_ctl); // Update the previous control variables
}

// Builds an empty flow-sized vector and hands it to ROL wrapped as a ROL vector.
template<int dim>
ROL::Ptr<ROL::Vector<double>> FlowConstraints<dim>::create_vector1()
{
    using VectorType = dealii::LinearAlgebra::distributed::Vector<double>;
    using VectorAdaptor = dealii::Rol::VectorAdaptor<VectorType>;

    VectorType des_var_sim;
    des_var_sim.reinit(dg->solution);// Initialize the simulation variables vector
    const bool has_ownership = false;
    VectorAdaptor des_var_sim_rol(Teuchos::rcp(&des_var_sim, has_ownership));// Create the ROL vector from the simulation variables vector and not transfer ownership to the ROL vector
    ROL::Ptr<ROL::Vector<double>> simulation_variables = ROL::makePtr<VectorAdaptor>(des_var_sim_rol); 
    return simulation_variables;
}

// Evaluates the flow residual at a given flow field and shape.
template<int dim>
void FlowConstraints<dim>
::value(
    ROL::Vector<double>& constraint_values,
    const ROL::Vector<double>& des_var_sim,
    const ROL::Vector<double>& des_var_ctl,
    double &/*tol*/
    )
{

    update_1(des_var_sim);
    update_2(des_var_ctl);

    try {
        dg->assemble_residual();
    } catch(const PHiLiP::ExcInconsistentNormals& e) {
    }
    auto &constraint = ROL_vector_to_dealii_vector_reference(constraint_values);
    constraint = dg->right_hand_side;
    const double l2_residual = dg->right_hand_side.l2_norm(); // Ordinary Euclidean norm of the residual vector
    const double dg_residual = dg->get_residual_l2norm (); // Mesh weighted norm of the residual vector
    if(i_print) std::cout << __PRETTY_FUNCTION__ 
                          << "\n l2_norm: " << l2_residual
                          << "\n dg_norm: " << dg_residual
                          << std::endl;
}

// Evaluates the mesh weighted norm of the residual vector at a given flow field and shape.
template<int dim>
double FlowConstraints<dim>
::dg_l2_norm(
    const ROL::Vector<double>& des_var_sim,
    const ROL::Vector<double>& des_var_ctl
    )
{

    update_1(des_var_sim);
    update_2(des_var_ctl);

    try {
        dg->assemble_residual();
        return dg->get_residual_l2norm ();
    } catch(const PHiLiP::ExcInconsistentNormals& e) {
    }
    return 1e+10;
}
    
// Multiplies a vector by the flow Jacobian with respect to the flow state. v_out = partial(R)/partial(u) * v_in
template<int dim>
void FlowConstraints<dim>
::applyJacobian_1(
    ROL::Vector<double>& output_vector,
    const ROL::Vector<double>& input_vector,
    const ROL::Vector<double>& des_var_sim,
    const ROL::Vector<double>& des_var_ctl,
    double& /*tol*/
    )
{

    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;
    update_1(des_var_sim);
    update_2(des_var_ctl);

    // Assemble the residual and compute the flow Jacobian with respect to the flow state.
    const bool compute_dRdW=true; const bool compute_dRdX=false; const bool compute_d2R=false;
    try {
        dg->assemble_residual(compute_dRdW, compute_dRdX, compute_d2R, flow_CFL_);
    } catch(const PHiLiP::ExcInconsistentNormals& e) {
    }

    // Multiply the input vector by the flow Jacobian with respect to the flow state.
    const auto &input_vector_v = ROL_vector_to_dealii_vector_reference(input_vector);
    auto &output_vector_v = ROL_vector_to_dealii_vector_reference(output_vector);
    this->dg->system_matrix.vmult(output_vector_v, input_vector_v);

    n_vmult += 1;
    dRdW_mult += 1;
}

// Multiplies a vector by the adjoint flow Jacobian. v_out = partial(R)/partial(u)^T * v_in
template<int dim>
void FlowConstraints<dim>
::applyAdjointJacobian_1( ROL::Vector<double>& output_vector,
const ROL::Vector<double>& input_vector,
const ROL::Vector<double>& des_var_sim,
const ROL::Vector<double>& des_var_ctl,
double& /*tol*/ )
{
    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;
    update_1(des_var_sim);
    update_2(des_var_ctl);

    // Assemble the residual and compute the flow Jacobian with respect to the flow state.
    const bool compute_dRdW=true; const bool compute_dRdX=false; const bool compute_d2R=false;
    dg->assemble_residual(compute_dRdW, compute_dRdX, compute_d2R, flow_CFL_);
    try {
        dg->assemble_residual(compute_dRdW, compute_dRdX, compute_d2R, flow_CFL_);
    } catch(const PHiLiP::ExcInconsistentNormals& e) {
    }

    const auto &input_vector_v = ROL_vector_to_dealii_vector_reference(input_vector);
    auto &output_vector_v = ROL_vector_to_dealii_vector_reference(output_vector);
    this->dg->system_matrix.Tvmult(output_vector_v, input_vector_v);

    n_vmult += 1;
    dRdW_mult += 1;
}

// Multiplies a vector by the inverse of the flow Jacobian with respect to the flow state. v_out = partial(R)/partial(u)^-1 * v_in
template<int dim>
void FlowConstraints<dim>
::applyInverseJacobian_1(
    ROL::Vector<double>& output_vector,
    const ROL::Vector<double>& input_vector,
    const ROL::Vector<double>& des_var_sim,
    const ROL::Vector<double>& des_var_ctl,
    double& /*tol*/ )
{

    update_1(des_var_sim);
    update_2(des_var_ctl);

    const bool compute_dRdW=true; const bool compute_dRdX=false; const bool compute_d2R=false;
    try {
        dg->assemble_residual(compute_dRdW, compute_dRdX, compute_d2R, flow_CFL_);
    } catch(const PHiLiP::ExcInconsistentNormals& e) {
    }

    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;

    // Input vector is copied into temporary non-const vector.
    auto input_vector_v = ROL_vector_to_dealii_vector_reference(input_vector);
    auto &output_vector_v = ROL_vector_to_dealii_vector_reference(output_vector);

    // Solve the linear system of equations using the linear solver.
    solve_linear (dg->system_matrix, input_vector_v, output_vector_v, this->linear_solver_param);
}

// Destroys the flow Jacobian preconditioner.
template<int dim>
void FlowConstraints<dim>
::destroy_JacobianPreconditioner_1()
{
    delete jacobian_prec;
    jacobian_prec = nullptr;
}

// Destroys the adjoint flow Jacobian preconditioner.
template<int dim>
void FlowConstraints<dim>
::destroy_AdjointJacobianPreconditioner_1()
{
    delete adjoint_jacobian_prec;
    adjoint_jacobian_prec = nullptr;
}

// Constructs the flow Jacobian preconditioner. Approximates Ru^-1 by an ILUT preconditioner.
template<int dim>
int FlowConstraints<dim>
::construct_JacobianPreconditioner_1(
    const ROL::Vector<double>& des_var_sim,
    const ROL::Vector<double>& des_var_ctl)
{
    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;
    update_1(des_var_sim);
    update_2(des_var_ctl);

    const bool compute_dRdW=true; const bool compute_dRdX=false; const bool compute_d2R=false;
    try {
        dg->assemble_residual(compute_dRdW, compute_dRdX, compute_d2R, flow_CFL_);
    } catch(const PHiLiP::ExcInconsistentNormals& e) {
    }

    // Assign the Jacobian matrix to the Epetra_CrsMatrix.
    Epetra_CrsMatrix * jacobian = const_cast<Epetra_CrsMatrix *>(&(dg->system_matrix.trilinos_matrix()));

    destroy_JacobianPreconditioner_1();
    Ifpack Factory;

    Teuchos::ParameterList List;

    std::string PrecType = "ILUT"; 
    List.set("fact: absolute threshold", 1e-5);      //1e-3);
    List.set("fact: relative threshold", 1.0+1e-2);  //1.01);//1.0+1e-2);
    if (solverType == SolverType::ILUT) {
        PrecType = "ILUT"; 
        List.set("fact: ilut level-of-fill", 50.0);        //50.0);
        List.set("fact: drop tolerance"    , 1e-8);      //0.0);//1e-12);
    }
    if (solverType == SolverType::ILU) {
        PrecType = "ILU"; 
        List.set("fact: level-of-fill", 1);
    }


    List.set("schwarz: reordering type", "rcm");
    const int OverlapLevel = 1; // one row of overlap among the processes
    jacobian_prec = Factory.Create(PrecType, jacobian, OverlapLevel); // Create the flow Jacobian preconditioner.
    assert (jacobian_prec != 0);

    IFPACK_CHK_ERR(jacobian_prec->SetParameters(List)); // Set the parameters for the flow Jacobian preconditioner.
    IFPACK_CHK_ERR(jacobian_prec->Initialize()); // Initialize the flow Jacobian preconditioner.
    IFPACK_CHK_ERR(jacobian_prec->Compute()); // Compute the flow Jacobian preconditioner.

    return 0;
}

// Constructs the adjoint flow Jacobian preconditioner. Approximates Ru^-T by an ILUT preconditioner.
template<int dim>
int FlowConstraints<dim>
::construct_AdjointJacobianPreconditioner_1(
    const ROL::Vector<double>& des_var_sim,
    const ROL::Vector<double>& des_var_ctl)
{
    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;
    update_1(des_var_sim);
    update_2(des_var_ctl);

    const bool compute_dRdW=true; const bool compute_dRdX=false; const bool compute_d2R=false;
    try {
        dg->assemble_residual(compute_dRdW, compute_dRdX, compute_d2R, flow_CFL_);
    } catch(const PHiLiP::ExcInconsistentNormals& e) {
    }

    Epetra_CrsMatrix * adjoint_jacobian = const_cast<Epetra_CrsMatrix *>(&(dg->system_matrix_transpose.trilinos_matrix()));

    destroy_AdjointJacobianPreconditioner_1();
    Ifpack Factory;

    Teuchos::ParameterList List;

    std::string PrecType = "ILUT"; 
    List.set("fact: absolute threshold", 1e-5);      //1e-3);
    List.set("fact: relative threshold", 1.0+1e-2);  //1.01);//1.0+1e-2);
    if (solverType == SolverType::ILUT) {
        PrecType = "ILUT"; 
        List.set("fact: ilut level-of-fill", 50.0);        //50.0);
        List.set("fact: drop tolerance"    , 1e-8);      //0.0);//1e-12);
    }
    if (solverType == SolverType::ILU) {
        PrecType = "ILU"; 
        List.set("fact: level-of-fill", 1);
    }

    List.set("schwarz: reordering type", "rcm");
    const int OverlapLevel = 1; // one row of overlap among the processes
    adjoint_jacobian_prec = Factory.Create(PrecType, adjoint_jacobian, OverlapLevel);
    assert (adjoint_jacobian_prec != 0);

    IFPACK_CHK_ERR(adjoint_jacobian_prec->SetParameters(List));
    IFPACK_CHK_ERR(adjoint_jacobian_prec->Initialize());
    IFPACK_CHK_ERR(adjoint_jacobian_prec->Compute());

    return 0;
}

// Multiplies a vector by the inverse of the flow Jacobian preconditioner. v_out = Ru^-1 * v_in
template<int dim>
void FlowConstraints<dim>
::applyInverseJacobianPreconditioner_1(
    ROL::Vector<double>& output_vector,
    const ROL::Vector<double>& input_vector,
    const ROL::Vector<double>& des_var_sim,
    const ROL::Vector<double>& des_var_ctl,
    double& /*tol*/ )
{
    (void) des_var_sim; // Preconditioner should be built.
    (void) des_var_ctl; // Preconditioner should be built.
    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;

    // Input vector is copied into temporary non-const vector.
    auto input_vector_v = ROL_vector_to_dealii_vector_reference(input_vector);
    auto &output_vector_v = ROL_vector_to_dealii_vector_reference(output_vector);

    Epetra_Vector input_trilinos(View,
                    dg->system_matrix.trilinos_matrix().DomainMap(),
                    input_vector_v.begin());
    Epetra_Vector output_trilinos(View,
                    dg->system_matrix.trilinos_matrix().RangeMap(),
                    output_vector_v.begin());
    jacobian_prec->ApplyInverse (input_trilinos, output_trilinos); // Apply the inverse of the flow Jacobian preconditioner to the input vector.

    n_vmult += 6;
    dRdW_mult += 6;
}

// Multiplies a vector by the inverse of the adjoint flow Jacobian preconditioner. v_out = Ru^-T * v_in
template<int dim>
void FlowConstraints<dim>
::applyInverseAdjointJacobianPreconditioner_1(
    ROL::Vector<double>& output_vector,
    const ROL::Vector<double>& input_vector,
    const ROL::Vector<double>& des_var_sim,
    const ROL::Vector<double>& des_var_ctl,
    double& /*tol*/ )
{
    (void) des_var_sim; // Preconditioner should be built.
    (void) des_var_ctl; // Preconditioner should be built.
    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;

    // Input vector is copied into temporary non-const vector.
    auto input_vector_v = ROL_vector_to_dealii_vector_reference(input_vector);
    auto &output_vector_v = ROL_vector_to_dealii_vector_reference(output_vector);

    Epetra_Vector input_trilinos(View,
                    dg->system_matrix_transpose.trilinos_matrix().DomainMap(),
                    input_vector_v.begin());
    Epetra_Vector output_trilinos(View,
                    dg->system_matrix_transpose.trilinos_matrix().RangeMap(),
                    output_vector_v.begin());
    adjoint_jacobian_prec->ApplyInverse (input_trilinos, output_trilinos);

    n_vmult += 6;
    dRdW_mult += 6;
}

// Multiplies a vector by the inverse of the adjoint flow Jacobian. v_out = Ru^-T * v_in
template<int dim>
void FlowConstraints<dim>
::applyInverseAdjointJacobian_1( ROL::Vector<double>& output_vector,
const ROL::Vector<double>& input_vector,
const ROL::Vector<double>& des_var_sim,
const ROL::Vector<double>& des_var_ctl,
double& /*tol*/ )
{
    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;
    update_1(des_var_sim);
    update_2(des_var_ctl);

    const bool compute_dRdW=true; const bool compute_dRdX=false; const bool compute_d2R=false;
    try {
        dg->assemble_residual(compute_dRdW, compute_dRdX, compute_d2R, flow_CFL_);
    } catch(const PHiLiP::ExcInconsistentNormals& e) {
    }

    // Input vector is copied into temporary non-const vector.
    auto input_vector_v = ROL_vector_to_dealii_vector_reference(input_vector);
    auto &output_vector_v = ROL_vector_to_dealii_vector_reference(output_vector);

    solve_linear (dg->system_matrix_transpose, input_vector_v, output_vector_v, this->linear_solver_param);
}

// Multiplies a vector by the flow Jacobian with respect to the shape. v_out = partial(R)/partial(X) * v_in
template<int dim>
void FlowConstraints<dim>
::applyJacobian_2( ROL::Vector<double>& output_vector,
const ROL::Vector<double>& input_vector,
const ROL::Vector<double>& des_var_sim,
const ROL::Vector<double>& des_var_ctl,
double& /*tol*/ )
{

    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;
    update_1(des_var_sim);
    update_2(des_var_ctl);

    // Multiply the dXvdXp matrix by the input vector to get the change in the volume nodes.
    const auto &input_vector_v = ROL_vector_to_dealii_vector_reference(input_vector);
    auto dXvdXp_input = dg->high_order_grid->volume_nodes;
    dXvdXp.vmult(dXvdXp_input, input_vector_v);

    auto &output_vector_v = ROL_vector_to_dealii_vector_reference(output_vector);

    // Assemble the residual and compute the flow Jacobian with respect to the shape.
    {
        const bool compute_dRdW=false; const bool compute_dRdX=true; const bool compute_d2R=false;
        try {
            dg->assemble_residual(compute_dRdW, compute_dRdX, compute_d2R, flow_CFL_);
        } catch(const PHiLiP::ExcInconsistentNormals& e) {
        }
        dg->dRdXv.vmult(output_vector_v, dXvdXp_input); // Multiply the dRdXv matrix by the change in the volume nodes to get the output vector.
    }

    n_vmult += 7;
    dRdX_mult += 1;
}

// Multiplies a vector by the adjoint flow Jacobian with respect to the shape. v_out = partial(R)/partial(X)^T * v_in
template<int dim>
void FlowConstraints<dim>
::applyAdjointJacobian_2( ROL::Vector<double>& output_vector,
const ROL::Vector<double>& input_vector,
const ROL::Vector<double>& des_var_sim,
const ROL::Vector<double>& des_var_ctl,
double& /*tol*/ )
{
    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;
    update_1(des_var_sim);
    update_2(des_var_ctl);

    const auto &input_vector_v = ROL_vector_to_dealii_vector_reference(input_vector);

    // Transpose reverse the sequence of multipling Partial(R)/Partial(X) and dXvdXp matrices.
    auto input_dRdXv = dg->high_order_grid->volume_nodes;
    {
        const bool compute_dRdW=false; const bool compute_dRdX=true; const bool compute_d2R=false;
        try {
            dg->assemble_residual(compute_dRdW, compute_dRdX, compute_d2R, flow_CFL_);
        } catch(const PHiLiP::ExcInconsistentNormals& e) {
        }
        dg->dRdXv.Tvmult(input_dRdXv, input_vector_v);
    }

    auto &output_vector_v = ROL_vector_to_dealii_vector_reference(output_vector);
    dXvdXp.Tvmult(output_vector_v, input_dRdXv);

    n_vmult += 7;
    dRdX_mult += 1;
}

// Multiplies a vector by the Hessian of the flow residual with respect to the flow state. Ruu^T * v_in
template<int dim>
void FlowConstraints<dim>
::applyAdjointHessian_11 ( ROL::Vector<double> &output_vector,
                                  const ROL::Vector<double> &dual,
                                  const ROL::Vector<double> &input_vector,
                                  const ROL::Vector<double> &des_var_sim,
                                  const ROL::Vector<double> &des_var_ctl,
                                  double &tol)
{
    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;
    (void) tol;
    // To avoid storing the large three dimensional tensor, we multiply the Hessian of the flow residual with respect to the flow state by the dual vector.
    dg->set_dual(ROL_vector_to_dealii_vector_reference(dual));
    dg->dual.update_ghost_values();
    update_1(des_var_sim);
    update_2(des_var_ctl);

    const bool compute_dRdW=false; const bool compute_dRdX=false; const bool compute_d2R=true;
    try {
        dg->assemble_residual(compute_dRdW, compute_dRdX, compute_d2R, flow_CFL_);
    } catch(const PHiLiP::ExcInconsistentNormals& e) {
    }
    // d2RdWdw contents dual
    dg->d2RdWdW.vmult(ROL_vector_to_dealii_vector_reference(output_vector), ROL_vector_to_dealii_vector_reference(input_vector));

    n_vmult += 6;
    d2R_mult += 1;
}

// Multiplies a vector by the Hessian of the flow residual with respect to the flow state and the shape. Rux^T * v_in
template<int dim>
void FlowConstraints<dim>
::applyAdjointHessian_12 ( ROL::Vector<double> &output_vector,
                                  const ROL::Vector<double> &dual,
                                  const ROL::Vector<double> &input_vector,
                                  const ROL::Vector<double> &des_var_sim,
                                  const ROL::Vector<double> &des_var_ctl,
                                  double &tol)
{
    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;
    (void) tol;
    update_1(des_var_sim);
    update_2(des_var_ctl);

    dg->set_dual(ROL_vector_to_dealii_vector_reference(dual));
    dg->dual.update_ghost_values();

    const auto &input_vector_v = ROL_vector_to_dealii_vector_reference(input_vector);

    auto input_d2RdWdX = dg->high_order_grid->volume_nodes;
    {
        const bool compute_dRdW=false; const bool compute_dRdX=false; const bool compute_d2R=true;
        try {
            dg->assemble_residual(compute_dRdW, compute_dRdX, compute_d2R, flow_CFL_);
        } catch(const PHiLiP::ExcInconsistentNormals& e) {
        }
        dg->d2RdWdX.Tvmult(input_d2RdWdX, input_vector_v);
    }

    auto &output_vector_v = ROL_vector_to_dealii_vector_reference(output_vector);
    dXvdXp.Tvmult(output_vector_v, input_d2RdWdX);

    n_vmult += 7;
    d2R_mult += 1;
}

// Multiplies a vector by the Hessian of the flow residual with respect to the shape and the flow state. Rux^T * v_in
template<int dim>
void FlowConstraints<dim>
::applyAdjointHessian_21 (
    ROL::Vector<double> &output_vector,
    const ROL::Vector<double> &dual,
    const ROL::Vector<double> &input_vector,
    const ROL::Vector<double> &des_var_sim,
    const ROL::Vector<double> &des_var_ctl,
    double &tol
    )
{
    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;
    (void) tol;
    update_1(des_var_sim);
    update_2(des_var_ctl);

    dg->set_dual(ROL_vector_to_dealii_vector_reference(dual));
    dg->dual.update_ghost_values();

    const auto &input_vector_v = ROL_vector_to_dealii_vector_reference(input_vector);

    auto dXvdXp_input = dg->high_order_grid->volume_nodes;
    dXvdXp.vmult(dXvdXp_input, input_vector_v);

    auto &output_vector_v = ROL_vector_to_dealii_vector_reference(output_vector);
    {
        const bool compute_dRdW=false; const bool compute_dRdX=false; const bool compute_d2R=true;
        try {
            dg->assemble_residual(compute_dRdW, compute_dRdX, compute_d2R, flow_CFL_);
        } catch(const PHiLiP::ExcInconsistentNormals& e) {
        }
        dg->d2RdWdX.vmult(output_vector_v, dXvdXp_input);
    }

    n_vmult += 7;
    d2R_mult += 1;
}

// Multiplies a vector by the Hessian of the flow residual with respect to the shape. Rxx^T * v_in
template<int dim>
void FlowConstraints<dim>
::applyAdjointHessian_22 (
    ROL::Vector<double> &output_vector,
    const ROL::Vector<double> &dual,
    const ROL::Vector<double> &input_vector,
    const ROL::Vector<double> &des_var_sim,
    const ROL::Vector<double> &des_var_ctl,
    double &tol
    )
{
    if (IS_VERBOSE > 0 && i_print) std::cout << __PRETTY_FUNCTION__ << std::endl;
    (void) tol;

    update_1(des_var_sim);
    update_2(des_var_ctl);

    dg->set_dual(ROL_vector_to_dealii_vector_reference(dual));
    dg->dual.update_ghost_values();

    const auto &input_vector_v = ROL_vector_to_dealii_vector_reference(input_vector);

    // dXv = (dXv/dXp) v.  v is a design-sized direction.
    auto dXvdXp_input = dg->high_order_grid->volume_nodes;
    dXvdXp.vmult(dXvdXp_input, input_vector_v);

    // w = d2(lambda·R)/dXv dXv * dXv.
    // d2RdXdX already contains the contraction with the Lagrange multiplier.
    auto d2RdXdX_dXvdXp_input = dg->high_order_grid->volume_nodes;
    {
        const bool compute_dRdW=false; const bool compute_dRdX=false; const bool compute_d2R=true;
        try {
            dg->assemble_residual(compute_dRdW, compute_dRdX, compute_d2R, flow_CFL_);
        } catch(const PHiLiP::ExcInconsistentNormals& e) {
        }
        dg->d2RdXdX.vmult(d2RdXdX_dXvdXp_input, dXvdXp_input);
    }

    // v_out = (dXv/dXp)^T w
    //       = (dXv/dXp)^T * d2(lambda·R)/dXv dXv * (dXv/dXp) v.
    // The mesh map is linear, so this is d2(lambda·R)/dXp dXp * v.
    auto &output_vector_v = ROL_vector_to_dealii_vector_reference(output_vector);
    dXvdXp.Tvmult(output_vector_v, d2RdXdX_dXvdXp_input);

    n_vmult += 8;
    d2R_mult += 1;
}

template<int dim>
void FlowConstraints<dim>::output_vtk(const int id) {
    dg->output_results_vtk(id);
}

template class FlowConstraints<PHILIP_DIM>;

} // PHiLiP namespace
