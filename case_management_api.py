#!/usr/bin/env python3
"""
PRS Case Management API Extension
Handles multiple problem instances in subdirectory structure

Compatible with legacy PS8 case format:
- NG1649821496_NUSA_TENGGARA_BARAT_33
- NG250925_JAKARTA_DEMO_1
- etc.

Author: Claude Code Assistant
Date: September 2025
Python Version: 3.12+
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime

from fastapi import APIRouter, HTTPException, Query, Request, BackgroundTasks, status
from pydantic import BaseModel, Field

from legacy_file_io_manager import LegacyFileIOManager
from core_models import PRSConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create API router for case management
case_router = APIRouter(prefix="/api/v1/cases", tags=["Case Management"])


class CaseListResponse(BaseModel):
    """Response model for case listing"""
    cases: List[Dict[str, Any]]
    total_count: int
    available_cases: List[str]


class CaseValidationResponse(BaseModel):
    """Response model for case validation"""
    case_id: str
    valid: bool
    issues: List[str]
    summary: Dict[str, Any]


class CaseOptimizationRequest(BaseModel):
    """Request model for case-specific optimization"""
    case_id: str = Field(..., description="Case ID (subdirectory name)")
    config_override: Optional[Dict[str, Any]] = Field(None, description="Configuration overrides")


class CaseBatchOptimizationRequest(BaseModel):
    """Request model for batch optimization"""
    case_ids: List[str] = Field(..., description="List of case IDs to optimize")
    config_override: Optional[Dict[str, Any]] = Field(None, description="Configuration overrides")
    max_parallel: int = Field(3, description="Maximum parallel optimizations")





@case_router.get("/validate/{case_id}", response_model=CaseValidationResponse)
async def validate_case(case_id: str):
    """
    Validate a specific problem case

    Checks:
    - Required CSV files exist
    - File formats are valid
    - Data consistency
    """

    try:
        io_manager = LegacyFileIOManager()

        # Check if case exists
        available_cases = io_manager.list_problem_instances()
        if case_id not in available_cases:
            raise HTTPException(
                status_code=404,
                detail=f"Case not found: {case_id}. Available cases: {', '.join(available_cases)}"
            )

        # Validate case
        validation = io_manager.validate_problem_instance(case_id)

        return CaseValidationResponse(
            case_id=case_id,
            valid=validation["valid"],
            issues=validation["issues"],
            summary=validation["summary"]
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to validate case {case_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Validation failed: {str(e)}")


def run_optimization_task(case_id: str, config_override: Optional[Dict[str, Any]], optimizer_getter):
    """
    Worker function to run a multi-period simulation and write legacy output for each period.
    """
    try:
        logger.info(f"BACKGROUND SIMULATION STARTED for case: {case_id}")

        # 1. Initial Setup
        optimizer = optimizer_getter()
        io_manager = LegacyFileIOManager()

        from correct_legacy_formatter import CorrectLegacyFormatter
        formatter = CorrectLegacyFormatter()

        if not optimizer:
            logger.error(f"Optimizer not available for background task on case: {case_id}")
            return

        # 2. Load initial data structures just once
        legacy_data = io_manager.read_legacy_problem_instance(case_id)
        hybrid_data = io_manager.convert_to_hybrid_format(legacy_data)

        # Prepare a reusable PRSData object shell
        import numpy as np
        import dataclasses
        from hybrid_prs_system import PRSData

        config = PRSConfig()
        config.n_personnel = hybrid_data['n_personnel']
        config.n_demands = hybrid_data['n_demands']

        prs_data = PRSData(
            demands=hybrid_data['demands'].copy(),  # Use a copy that we can modify
            demand_coordinates=hybrid_data['demand_coordinates'],
            demand_time_windows=hybrid_data['demand_time_windows'],
            personnel_capacities=hybrid_data['personnel_capacities'],
            personnel_coordinates=hybrid_data['personnel_coordinates'],
            personnel_skills=hybrid_data['personnel_skills'],
            distance_matrix=np.zeros((0, 0)),
            time_matrix=np.zeros((0, 0)),
            config=config
        )

        # Prepare the original input data dict for the formatter (it's constant)
        input_data_dict = {
            'demand_points': legacy_data.demand_points.to_dict('records'),
            'demands': legacy_data.demands.to_dict('records'),
            'personnel': legacy_data.personnel.to_dict('records'),
            'demand_time_windows': prs_data.demand_time_windows.tolist()
        }

        num_days = 10

        # --- SIMULATION LOOP ---
        for day in range(num_days):
            logger.info(f"--- Starting simulation for Day {day} ---")

            # 1. Run one step of optimization on the current state
            solution, final_prs_data = optimizer.run_single_optimization_step(prs_data)
            logger.info(f"Day {day} optimization complete. Feasible: {solution.feasible}")

            # 2. Prepare data for the formatter for this specific day
            optimization_results_dict = {
                'solution': solution.to_dict(),
                'execution_time': solution.solver_time,
                'feasible': solution.feasible,
                'time_matrix': final_prs_data.time_matrix.tolist()
            }

            # 3. Write this day's output using the formatter's sub-methods
            num_solutions = 1  # We generate one solution per day
            num_personnel = config.n_personnel
            case_output_dir = formatter.results_dir / case_id
            case_output_dir.mkdir(parents=True, exist_ok=True)

            for sol_id in range(num_solutions):
                demand_file = case_output_dir / f"demand_status_solution{sol_id}_day{day}.csv"
                formatter._create_demand_status(demand_file, sol_id, day, input_data_dict, optimization_results_dict)

                personnel_file = case_output_dir / f"personnel_status_solution{sol_id}_day{day}.csv"
                formatter._create_personnel_status(personnel_file, sol_id, day, input_data_dict, optimization_results_dict)

                for pers_id in range(num_personnel):
                    route_file = case_output_dir / f"routes_and_schedules_solution{sol_id}_day{day}_personnel{pers_id}.csv"
                    formatter._create_routes_and_schedules(route_file, sol_id, day, pers_id, input_data_dict, optimization_results_dict)

            # 4. Update state for the next iteration
            # Set demand to 0 for demands that were served in the solution
            assignments = solution.assignments
            for i, personnel_id in enumerate(assignments):
                if personnel_id != -1:  # If demand 'i' was served
                    prs_data.demands[i] = 0

            # Stop simulation if all demands are met
            if np.sum(prs_data.demands) == 0:
                logger.info(f"All demands met at Day {day}. Ending simulation early.")
                break

        # --- POST-SIMULATION: Write summary files ---
        logger.info("--- Simulation loop finished. Writing summary files. ---")
        # Use the results from the very first day for summary files as a representative
        first_day_prs_data = dataclasses.replace(prs_data, demands=hybrid_data['demands'])
        first_day_solution, first_day_final_data = optimizer.run_single_optimization_step(first_day_prs_data)
        final_results_dict = {
            'solution': first_day_solution.to_dict(),
            'time_matrix': first_day_final_data.time_matrix.tolist()
        }

        formatter._create_prs_info_json(case_output_dir / "prs_info.json", case_id)
        formatter._create_overall_solution_info(case_output_dir / "overall_solution_info.csv", final_results_dict, input_data_dict)
        formatter._create_value_paths(case_output_dir / "value_paths_0.csv", final_results_dict)
        # Create the summary "solution_info_per_day" which shows the evolution
        # This requires a different logic, for now we leave it as it is, showing final state.
        for sol_id in range(num_solutions):
            formatter._create_solution_info_per_day(case_output_dir / f"solution_info_per_day_solution{sol_id}.csv", sol_id, num_days, final_results_dict, input_data_dict)

        logger.info(f"BACKGROUND SIMULATION FINISHED for case: {case_id}")

    except Exception as e:
        logger.error(f"Background simulation failed for case {case_id}: {e}", exc_info=True)


@case_router.post("/optimize", status_code=status.HTTP_202_ACCEPTED)
async def optimize_specific_case(payload: CaseOptimizationRequest, request: Request, background_tasks: BackgroundTasks):
    """
    Accepts an optimization request, provides a time estimate, and starts the process in the background.
    Responds immediately to prevent timeouts.
    """
    optimizer = request.app.state.optimizer
    if not optimizer:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Optimizer not available")

    io_manager = LegacyFileIOManager()
    
    # Validate case and get summary for estimation
    validation_result = io_manager.validate_problem_instance(payload.case_id)
    if not validation_result["valid"]:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, 
            detail=f"Case not found or is invalid: {payload.case_id}. Issues: {validation_result['issues']}"
        )

    # --- Start Time Estimation Logic ---
    summary = validation_result.get("summary", {})
    n_demands = summary.get("demands", 1)
    n_personnel = summary.get("personnel", 1)
    
    # Heuristic formula: base time + (demands * personnel * interaction_factor)
    base_time = 10.0
    interaction_factor = 5.0 # Calibrated to be roughly 30s for a 2x2 case
    estimated_time = base_time + (n_demands * n_personnel * interaction_factor)
    # --- End Time Estimation Logic ---

    optimizer_getter = lambda: request.app.state.optimizer

    background_tasks.add_task(
        run_optimization_task, 
        payload.case_id, 
        payload.config_override,
        optimizer_getter
    )

    return {
        "status": "accepted",
        "case_id": payload.case_id,
        "message": "Optimization has been started in the background. Results will be available in the Outputs directory.",
        "estimated_completion_time_seconds": round(estimated_time, 2)
    }





@case_router.get("/results/{case_id}")
async def get_case_results(
    case_id: str,
    result_format: str = Query("json", description="Result format: json, csv, txt")
):
    """
    Get optimization results for a specific case by listing files in its result directory.
    """

    try:
        # Construct the direct path to the case's results directory
        case_results_dir = Path("./Outputs/results") / case_id

        if not case_results_dir.is_dir():
            raise HTTPException(
                status_code=404,
                detail=f"No results directory found for case: {case_id}"
            )

        case_results = []
        for result_file in case_results_dir.iterdir():
            if result_file.is_file():
                case_results.append({
                    "file_path": str(result_file),
                    "file_name": result_file.name,
                    "file_size": result_file.stat().st_size,
                    "modified_time": datetime.fromtimestamp(
                        result_file.stat().st_mtime
                    ).isoformat()
                })

        if not case_results:
            raise HTTPException(
                status_code=404,
                detail=f"Result directory for case: {case_id} is empty."
            )

        # Sort by modification time (most recent first)
        case_results.sort(key=lambda x: x["modified_time"], reverse=True)

        return {
            "case_id": case_id,
            "results_found": len(case_results),
            "files": case_results
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get results for case {case_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get results: {str(e)}")


@case_router.delete("/results/{case_id}")
async def delete_case_results(case_id: str):
    """
    Delete all optimization results for a specific case

    WARNING: This action cannot be undone
    """

    try:
        results_dir = Path("./Outputs/results")
        deleted_files = []

        # Find and delete all result files for this case
        for result_file in results_dir.rglob(f"*{case_id}*"):
            if result_file.is_file():
                file_info = {
                    "file_path": str(result_file),
                    "file_name": result_file.name,
                    "file_size": result_file.stat().st_size
                }
                result_file.unlink()  # Delete file
                deleted_files.append(file_info)

        if not deleted_files:
            raise HTTPException(
                status_code=404,
                detail=f"No results found to delete for case: {case_id}"
            )

        return {
            "status": "deleted",
            "case_id": case_id,
            "deleted_files_count": len(deleted_files),
            "deleted_files": deleted_files,
            "timestamp": datetime.now().isoformat()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete results for case {case_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete results: {str(e)}")


def main():
    """Demo of case management functionality"""

    print("📁 PRS Case Management Demo")
    print("=" * 50)

    # Initialize file I/O manager
    io_manager = LegacyFileIOManager()

    # List available cases
    cases = io_manager.list_problem_instances()
    print(f"Available cases: {len(cases)}")
    for case in cases:
        print(f"  - {case}")

    # Validate each case
    print(f"\n🔍 Validating cases...")
    for case in cases:
        validation = io_manager.validate_problem_instance(case)
        status = "✅ VALID" if validation["valid"] else "❌ INVALID"
        print(f"  {case}: {status}")

        if validation["issues"]:
            for issue in validation["issues"]:
                print(f"    - {issue}")

    print(f"\n📊 Case summary:")
    print(f"  Total cases: {len(cases)}")

    # Demonstrate case optimization
    if cases:
        sample_case = cases[0]
        print(f"\n🚀 Demo optimization for case: {sample_case}")

        try:
            # Local import to avoid circular dependency
            from hybrid_prs_system import HybridPRSOptimizer
            config = PRSConfig()
            optimizer = HybridPRSOptimizer(config)

            solution = optimizer.optimize_from_legacy_inputs(sample_case)
            print(f"  Status: {'✅ SUCCESS' if solution.feasible else '❌ FAILED'}")
            print(f"  Execution time: {solution.solver_time:.2f}s")
            print(f"  Objectives: {solution.objectives}")

        except Exception as e:
            print(f"  Error: {e}")

    print("\n✅ Case management demo completed")


if __name__ == "__main__":
    main()