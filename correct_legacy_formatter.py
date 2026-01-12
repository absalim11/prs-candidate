#!/usr/bin/env python3
"""
Correct Legacy Output Formatter untuk PRS
Menghasilkan output sesuai format sample yang tepat di /Outputs/sample/
"""

import os
import json
import csv
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
import pandas as pd
import numpy as np

class CorrectLegacyFormatter:
    """Format output sesuai dengan sample legacy yang benar"""

    def __init__(self, output_base_dir: str = "./Outputs"):
        self.output_base_dir = Path(output_base_dir)
        self.results_dir = self.output_base_dir / "results"

    def _calculate_average_demand_completion_time(self, input_data: Dict, results: Dict) -> float:
        """Calculate average time to complete demands (in hours)."""
        solution = results.get('solution', {})
        time_matrix = np.array(results.get('time_matrix', []))
        assignments = solution.get('assignments', [])
        routes = solution.get('routes', [])
        demands_input = input_data.get('demands', [])
        demand_time_windows = input_data.get('demand_time_windows', [])

        if time_matrix.size == 0 or len(routes) == 0:
            return 0.0

        completion_times = []

        for demand_idx, demand in enumerate(demands_input):
            if demand_idx >= len(assignments):
                continue

            personnel_id = assignments[demand_idx]
            if personnel_id == -1:  # Not served
                continue

            personnel_route = [loc for loc in routes[personnel_id] if loc >= 0]
            demand_id_in_route = demand_idx + 1

            if demand_id_in_route not in personnel_route:
                continue

            try:
                demand_pos = personnel_route.index(demand_id_in_route)
                current_time = 8.0  # Start at 8 AM

                # Simulate route to this demand
                for leg_idx in range(demand_pos + 1):
                    if leg_idx == 0:
                        continue
                    source_id = personnel_route[leg_idx - 1]
                    target_id = personnel_route[leg_idx]

                    travel_duration = time_matrix[source_id][target_id]
                    arrival_time = current_time + travel_duration

                    earliest_start = 8.0
                    if target_id > 0 and (target_id - 1) < len(demand_time_windows):
                        earliest_start = demand_time_windows[target_id - 1][0]

                    service_start = max(arrival_time, earliest_start)
                    service_completion = service_start + 1.0  # 1 hour service
                    current_time = service_completion

                    if target_id == demand_id_in_route:
                        completion_times.append(service_completion)
                        break

            except (ValueError, IndexError):
                continue

        if not completion_times:
            return 0.0

        return np.mean(completion_times)

    def _calculate_transportation_risk(self, results: Dict) -> float:
        """Calculate transportation risk as normalized total distance."""
        solution = results.get('solution', {})
        objectives = solution.get('objectives', [0, 0, 0, 0])

        # Use total distance (objective 0) as a proxy for transportation risk
        total_distance = objectives[0] if len(objectives) > 0 else 0.0

        # Normalize by number of demands to get risk per demand
        assignments = solution.get('assignments', [])
        num_served = np.sum(np.array(assignments) != -1)

        if num_served == 0:
            return 0.0

        return float(total_distance / num_served)

    def _create_prs_info_json(self, file_path: Path, case_id: str):
        """Create prs_info.json sesuai format sample"""

        # Extract info from case_id (misal: NG241222175324_NUSA_TENGGARA_BARAT_3)
        parts = case_id.split('_')
        disaster_id = parts[-1] if len(parts) > 0 else "1"
        region = '_'.join(parts[1:-1]) if len(parts) > 2 else "UNKNOWN_REGION"

        prs_info = {
            "date_created": datetime.now().strftime("%Y-%m-%d"),
            "disaster_name": "Emergency Response" if "JAKARTA" in region else "Gempa Bumi",
            "disaster_id": disaster_id,
            "user_id": 13,
            "username": "hybrid_prs_user"
        }

        with open(file_path, 'w') as f:
            json.dump(prs_info, f)

    def _create_overall_solution_info(self, file_path: Path, results: Dict, input_data: Dict = None):
        """Create overall_solution_info.csv using REAL data"""

        solution = results.get('solution', {})

        with open(file_path, 'w', newline='') as f:
            writer = csv.writer(f)

            # Header - matching legacy format
            writer.writerow([
                "solution_id", " service_id", " planning_horizon_length ",
                "average_demand_completion_time", " transportation_risk"
            ])

            # The new system produces one definitive solution. We represent it as solution_id 0.
            planning_horizon = solution.get('total_time', 0.0)

            # Calculate metrics
            if input_data is not None:
                avg_completion_time = self._calculate_average_demand_completion_time(input_data, results)
                transportation_risk = self._calculate_transportation_risk(results)
            else:
                avg_completion_time = None
                transportation_risk = None

            # Handle None before formatting
            horizon_str = "N/A" if planning_horizon is None else f" {planning_horizon:.4f}"
            avg_time_str = "N/A" if avg_completion_time is None else f" {avg_completion_time:.4f}"
            risk_str = "N/A" if transportation_risk is None else f" {transportation_risk:.4f}"

            writer.writerow([
                "0",
                " evacuation",
                horizon_str,
                avg_time_str,
                risk_str
            ])

    def _create_solution_info_per_day(self, file_path: Path, solution_id: int, num_days: int, results: Dict, input_data: Dict = None):
        """Create solution_info_per_day_solutionX.csv using REAL data"""

        solution = results.get('solution', {})
        assignments = np.array(solution.get('assignments', []))
        objectives = solution.get('objectives', [0, 0, 0, 0])

        # Calculate total unsatisfied demand from the real solution
        total_unsatisfied_demand = objectives[3] if len(objectives) > 3 else np.sum(assignments == -1)

        # Get fairness value from the real solution (2nd objective, index 1)
        fairness_value = objectives[1] if len(objectives) > 1 else 0.0

        # Calculate additional metrics if input_data is provided
        if input_data is not None:
            avg_completion_time = self._calculate_average_demand_completion_time(input_data, results)
            transportation_risk = self._calculate_transportation_risk(results)
        else:
            avg_completion_time = None
            transportation_risk = None

        with open(file_path, 'w', newline='') as f:
            writer = csv.writer(f)

            # Header
            writer.writerow([
                "solution_id", " service_id", " period", " unsatisfied_demand",
                " average_demand_completion_time", " fairness", " transportation_risk"
            ])

            # Handle None before formatting
            unsatisfied_str = "N/A" if total_unsatisfied_demand is None else f" {total_unsatisfied_demand}"
            fairness_str = "N/A" if fairness_value is None else f" {fairness_value:.6f}"
            avg_time_str = "N/A" if avg_completion_time is None else f" {avg_completion_time:.4f}"
            risk_str = "N/A" if transportation_risk is None else f" {transportation_risk:.4f}"

            # The new optimizer gives one final solution. We represent this final state for each day.
            for day in range(num_days):
                writer.writerow([
                    str(solution_id),
                    " evacuation",
                    str(day),
                    unsatisfied_str,
                    avg_time_str,
                    fairness_str,
                    risk_str
                ])

    def _create_demand_status(self, file_path: Path, solution_id: int, day: int,
                             input_data: Dict, results: Dict):
        """Create demand_status_solutionX_dayY.csv using REAL data and calculated times."""

        solution = results.get('solution', {})
        time_matrix = np.array(results.get('time_matrix', []))
        assignments = solution.get('assignments', [])
        routes = solution.get('routes', [])
        demand_points = input_data.get('demand_points', [])
        demands_input = input_data.get('demands', [])
        demand_time_windows = input_data.get('demand_time_windows', [])

        with open(file_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "solution_id", " service_id", " period", " demand_id",
                " unsatisfied_demand", " service_start_time", " service_completion_time",
                " duration_of_the_service_provided"
            ])

            # FIXED: Iterate over demands (not demand_points) to match assignments array
            for demand_idx, demand in enumerate(demands_input):
                # Get demand point info
                demand_point_id = int(demand.get('Demand point ID', -1))
                if demand_point_id >= 0 and demand_point_id < len(demand_points):
                    demand_point = demand_points[demand_point_id]
                    demand_id_name = demand_point.get('Name', f'Location_{demand_point_id}')
                else:
                    demand_id_name = f'Demand_{demand_idx}'

                original_amount = demand.get('Amount of demand', 10)

                is_served = False
                if demand_idx < len(assignments):
                    is_served = assignments[demand_idx] != -1

                if is_served and day == 0:  # Only calculate for day 0
                    unsatisfied = 0

                    # --- Time Simulation Logic for this specific demand ---
                    personnel_id = assignments[demand_idx]
                    personnel_route = [loc for loc in routes[personnel_id] if loc >= 0]

                    current_time_hours = 8.0  # Start day at 8 AM
                    service_start_hours = -1
                    service_completion_hours = -1
                    service_duration_hours = 1.0  # Assume 1 hour service

                    try:
                        # Routes use 1-based indexing for demands (0 is depot)
                        # demand_idx is 0-based, so we need to search for (demand_idx + 1) in route
                        demand_id_in_route = demand_idx + 1

                        # Find position of this demand in the personnel's route
                        if demand_id_in_route in personnel_route:
                            demand_pos_in_route = personnel_route.index(demand_id_in_route)

                            # Simulate route up to this demand
                            for leg_index in range(demand_pos_in_route + 1):
                                if leg_index == 0:
                                    continue  # Skip depot start

                                source_id = personnel_route[leg_index - 1]
                                target_id = personnel_route[leg_index]

                                travel_duration = time_matrix[source_id][target_id]
                                arrival_time = current_time_hours + travel_duration

                                # Get time window for target
                                earliest_start = 8.0
                                if target_id > 0 and (target_id - 1) < len(demand_time_windows):
                                    earliest_start = demand_time_windows[target_id - 1][0]

                                service_start = max(arrival_time, earliest_start)
                                service_completion = service_start + service_duration_hours
                                current_time_hours = service_completion

                                if target_id == demand_id_in_route:
                                    service_start_hours = service_start
                                    service_completion_hours = service_completion
                                    break
                        else:
                            # Demand assigned but not in route - shouldn't happen
                            service_start_hours = -1
                            service_completion_hours = -1

                        service_start_str = self._format_time(service_start_hours)
                        service_end_str = self._format_time(service_completion_hours)
                        duration_str = f"{service_duration_hours:.0f}"

                    except (ValueError, IndexError, KeyError) as e:
                        # Fallback to basic served status without time details
                        service_start_str = "08 : 00"
                        service_end_str = "09 : 00"
                        duration_str = "1"

                else:
                    unsatisfied = original_amount
                    service_start_str = "-"
                    service_end_str = "00 : 00"
                    duration_str = "0"

                writer.writerow([
                    str(solution_id), " evacuation", f" {day}", f" {demand_id_name}",
                    f" {unsatisfied}", f" {service_start_str}", f" {service_end_str}", f" {duration_str}"
                ])

    def _create_personnel_status(self, file_path: Path, solution_id: int, day: int,
                               input_data: Dict, results: Dict):
        """Create personnel_status_solutionX_dayY.csv using REAL data"""

        solution = results.get('solution', {})
        schedules = np.array(solution.get('schedules', []))
        routes = solution.get('routes', [])
        personnel_input = input_data.get('personnel', [])
        demand_points = input_data.get('demand_points', [])

        with open(file_path, 'w', newline='') as f:
            writer = csv.writer(f)

            # Header - matching legacy format
            writer.writerow([
                "solution_id", " service_id", " period", " personnel_id", " work_load",
                " workload_type", " location", " utilization"
            ])

            # The new optimizer provides a single final schedule. We will represent this
            # final state for each day to match the legacy file structure.
            for i, person in enumerate(personnel_input):
                team_name = person.get('Team Member(s)', f'Team_{i}')

                workload = 0.0
                if i < len(schedules):
                    # Assuming schedule represents hours worked in the periods
                    workload = np.sum(schedules[i])

                is_working = workload > 0

                if is_working:
                    workload_type = "working"
                    # Find the first actual location visited from the route
                    location = f"Depot_{i}" # Default to depot
                    if i < len(routes):
                        personnel_route = routes[i]
                        # Find first element > 0 (depot is 0)
                        first_stop = next((loc for loc in personnel_route if loc > 0), None)
                        if first_stop is not None and (first_stop - 1) < len(demand_points):
                            location = demand_points[first_stop - 1].get('Name', f'Location_{first_stop}')
                    # Utilization as ratio of working hours to a standard 8-hour day
                    utilization = min(1.0, workload / 8.0) 
                else:
                    workload_type = "resting"
                    location = f"Depot_{i}"
                    utilization = 0.0

                writer.writerow([
                    str(solution_id), " evacuation", f" {day}", f" {team_name}",
                    f" {workload:.1f}", f" {workload_type}", f" {location}", f" {utilization:.1f}"
                ])

    def _create_routes_and_schedules(self, file_path: Path, solution_id: int, day: int,
                                   personnel_id: int, input_data: Dict, results: Dict):
        """Create routes_and_schedules_... using REAL route and TIME data"""

        solution = results.get('solution', {})
        time_matrix = np.array(results.get('time_matrix', []))
        routes = solution.get('routes', [])
        demand_points = input_data.get('demand_points', [])
        personnel_input = input_data.get('personnel', [])
        demand_time_windows = input_data.get('demand_time_windows', [])

        # Create a mapping from location ID to name for quick lookup
        location_id_to_name = {int(dp['ID']): dp['Name'] for dp in demand_points}
        depot_id = personnel_input[personnel_id].get('Depot ID', 0) if personnel_id < len(personnel_input) else 0
        location_id_to_name[int(depot_id)] = f"Depot_{depot_id}"

        with open(file_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "source", " target", " travel_duration", " arrival_time_to_destination",
                " service_start_time_at_destination", " service_completion_time_at_destination"
            ])

            if personnel_id < len(routes) and not time_matrix.size == 0:
                personnel_route = [loc for loc in routes[personnel_id] if loc >= 0]

                # Simulate only for day 0, as the solution is final
                if day == 0 and len(personnel_route) > 1:
                    current_time_hours = 8.0  # Assume workday starts at 8 AM

                    for i in range(len(personnel_route) - 1):
                        source_id = personnel_route[i]
                        target_id = personnel_route[i+1]

                        source_name = location_id_to_name.get(source_id, f"Location_{source_id}")
                        target_name = location_id_to_name.get(target_id, f"Location_{target_id}")

                        # --- Time Simulation Logic ---
                        travel_duration_hours = time_matrix[source_id][target_id]
                        arrival_time_hours = current_time_hours + travel_duration_hours

                        # Get time window for target destination (if it's a demand point)
                        earliest_start_hours = 8.0 # Default for depot
                        if target_id > 0 and (target_id - 1) < len(demand_time_windows):
                            earliest_start_hours = demand_time_windows[target_id - 1][0]

                        # Service can only start after arrival and within the time window
                        service_start_hours = max(arrival_time_hours, earliest_start_hours)
                        
                        # Assume a fixed 1-hour service duration for now
                        service_duration_hours = 1.0
                        service_completion_hours = service_start_hours + service_duration_hours

                        # Update current time for the next leg of the journey
                        current_time_hours = service_completion_hours

                        writer.writerow([
                            source_name, 
                            f" {target_name}", 
                            f" {travel_duration_hours:.6f}", 
                            f" {self._format_time(arrival_time_hours)}",
                            f" {self._format_time(service_start_hours)}", 
                            f" {self._format_time(service_completion_hours)}"
                        ])

    def _create_value_paths(self, file_path: Path, results: Dict):
        """Create value_paths_0.csv using REAL data"""

        solution = results.get('solution', {})
        objectives = solution.get('objectives', [0])
        iterations = solution.get('iterations', 1)

        # The new optimizer doesn't expose iteration paths, so we write a single line
        # representing the final state.
        primary_objective_value = objectives[0] if objectives else 0.0

        with open(file_path, 'w', newline='') as f:
            writer = csv.writer(f)

            writer.writerow(["iteration", " objective_value", " solution_quality", " convergence_status"])

            # Handle None before formatting
            obj_str = "N/A" if primary_objective_value is None else f" {primary_objective_value:.3f}"

            writer.writerow([
                str(iterations),
                obj_str,
                " 1.000",  # Final solution is considered full quality
                " final"
            ])

    def _format_time(self, hours: float) -> str:
        """Converts a float hour value (e.g., 8.5) to a 'HH : MM' string."""
        if hours is None or hours < 0:
            return "-"
        h = int(hours)
        m = int((hours - h) * 60)
        return f"{h:02d} : {m:02d}"

def main():
    """Demo of correct legacy formatter"""

    print("📁 Correct Legacy Output Formatter")
    print("=" * 50)
    print("ℹ️  NOTE: This formatter is now integrated with the multi-period simulation.")
    print("ℹ️  The generate_legacy_output() method has been removed.")
    print("ℹ️  Individual file creation methods (_create_*) are now called directly")
    print("ℹ️  from the run_optimization_task() function in case_management_api.py")
    print("=" * 50)
    print("")
    print("Available formatter methods:")
    formatter = CorrectLegacyFormatter()
    methods = [m for m in dir(formatter) if m.startswith('_create_')]
    for method in methods:
        print(f"  - {method}")
    print("")
    print("✅ Formatter ready for use in multi-period simulation")

if __name__ == "__main__":
    main()