#!/usr/bin/env python3
"""
Legacy Compatible File I/O Manager
Handles CSV format files sesuai dengan legacy project cp-respondorv2/PS8

Author: Claude Code Assistant
Date: September 2025
Python Version: 3.12+
"""

import os
import csv
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LegacyPRSData:
    """Data structure matching legacy PS8 format"""

    # Location data
    demand_points: pd.DataFrame      # Demand_points_iov.csv
    depot_points: pd.DataFrame       # Depots_iov_dynamic.csv
    resting_points: pd.DataFrame     # Resting_points_iov.csv

    # Dynamic data
    demands: pd.DataFrame            # Demands_iov_dynamic.csv
    personnel: pd.DataFrame          # Personnel_iov_dynamic.csv

    # Configuration
    services: pd.DataFrame           # Services_iov.csv
    settings: pd.DataFrame           # Settings_iov_dynamic.csv

    # Network data (optional)
    networks: Dict[str, pd.DataFrame] = None  # Network_alpha_*.csv files


class LegacyFileIOManager:
    """File I/O Manager compatible with legacy PS8 CSV format"""

    def __init__(self, inputs_dir: str = "./Inputs"):
        self.inputs_dir = Path(inputs_dir)
        self.outputs_dir = Path("./Outputs")

        # Ensure directories exist
        self.inputs_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def read_legacy_problem_instance(self, instance_dir: str = None) -> LegacyPRSData:
        """
        Read complete problem instance from legacy CSV format
        Compatible with cp-respondorv2/PS8 structure
        """

        if instance_dir:
            # Read from specific instance directory
            input_path = self.inputs_dir / instance_dir
        else:
            # Read from main Inputs directory
            input_path = self.inputs_dir

        if not input_path.exists():
            raise FileNotFoundError(f"Input directory not found: {input_path}")

        logger.info(f"Reading legacy problem instance from: {input_path}")

        try:
            # Read location master data
            demand_points = self._read_csv_safe(input_path / "Demand_points_iov.csv")
            depot_points = self._read_csv_safe(input_path / "Depots_iov_dynamic.csv")
            resting_points = self._read_csv_safe(input_path / "Resting_points_iov.csv")

            # Read dynamic data
            demands = self._read_csv_safe(input_path / "Demands_iov_dynamic.csv")
            personnel = self._read_csv_safe(input_path / "Personnel_iov_dynamic.csv")

            # Read configuration
            services = self._read_csv_safe(input_path / "Services_iov.csv")
            settings = self._read_csv_safe(input_path / "Settings_iov_dynamic.csv")

            # Read network files (optional)
            networks = self._read_network_files(input_path)

            # Create data structure
            prs_data = LegacyPRSData(
                demand_points=demand_points,
                depot_points=depot_points,
                resting_points=resting_points,
                demands=demands,
                personnel=personnel,
                services=services,
                settings=settings,
                networks=networks
            )

            logger.info(f"Successfully loaded problem instance:")
            logger.info(f"  - Demand points: {len(demand_points)}")
            logger.info(f"  - Demands: {len(demands)}")
            logger.info(f"  - Personnel: {len(personnel)}")
            logger.info(f"  - Services: {len(services)}")
            if networks:
                logger.info(f"  - Network files: {list(networks.keys())}")

            return prs_data

        except Exception as e:
            logger.error(f"Failed to read problem instance: {e}")
            raise

    def _read_csv_safe(self, file_path: Path) -> pd.DataFrame:
        """Safely read CSV file with error handling"""

        if not file_path.exists():
            logger.warning(f"File not found: {file_path}, returning empty DataFrame")
            return pd.DataFrame()

        try:
            # Read CSV with flexible parsing
            df = pd.read_csv(file_path, encoding='utf-8')

            # Clean column names (remove extra spaces)
            df.columns = df.columns.str.strip()

            logger.debug(f"Read {len(df)} rows from {file_path.name}")
            return df

        except Exception as e:
            logger.error(f"Error reading {file_path}: {e}")
            return pd.DataFrame()

    def _read_network_files(self, input_path: Path) -> Dict[str, pd.DataFrame]:
        """Read network alpha files if they exist"""

        networks = {}

        # Look for Network_alpha_*.csv files
        for alpha_file in input_path.glob("Network_alpha_*.csv"):
            try:
                alpha_value = alpha_file.stem.split('_')[-1]  # Extract alpha value
                networks[f"alpha_{alpha_value}"] = pd.read_csv(alpha_file)
                logger.debug(f"Loaded network file: {alpha_file.name}")
            except Exception as e:
                logger.warning(f"Failed to read network file {alpha_file}: {e}")

        return networks if networks else None

    def convert_to_hybrid_format(self, legacy_data: LegacyPRSData) -> Dict[str, Any]:
        """
        Convert legacy data format to hybrid system format
        Maps legacy PS8 structure to modern optimization format
        """

        logger.info("Converting legacy data to hybrid format...")

        try:
            # Extract demand information
            demand_coords = []
            demand_amounts = []
            demand_time_windows = []

            if not legacy_data.demands.empty and not legacy_data.demand_points.empty:
                # Merge demand points with demand details
                merged_demands = legacy_data.demands.merge(
                    legacy_data.demand_points,
                    left_on='Demand point ID',
                    right_on='ID',
                    how='left',
                    suffixes=('_demand', '_point')
                )

                # Extract coordinates
                for _, row in merged_demands.iterrows():
                    lat = row.get('Latitude', 0.0)
                    lon = row.get('Longitude', 0.0)
                    demand_coords.append([float(lat), float(lon)])

                    # Extract demand amount
                    amount = row.get('Amount of demand', 1.0)
                    demand_amounts.append(float(amount))

                    # Extract time windows
                    start_time = self._parse_time(row.get('Earliest start time', '08:00'))
                    end_time = self._parse_time(row.get('Latest finish time', '18:00'))
                    demand_time_windows.append([start_time, end_time])

            # Extract personnel information
            personnel_coords = []
            personnel_capacities = []
            personnel_skills = []

            if not legacy_data.personnel.empty:
                for _, row in legacy_data.personnel.iterrows():
                    # Use depot coordinates for personnel home location
                    depot_id = row.get('Depot ID', 0)
                    if not legacy_data.demand_points.empty:
                        depot_row = legacy_data.demand_points[
                            legacy_data.demand_points['ID'] == depot_id
                        ]
                        if not depot_row.empty:
                            lat = float(depot_row.iloc[0]['Latitude'])
                            lon = float(depot_row.iloc[0]['Longitude'])
                            personnel_coords.append([lat, lon])
                        else:
                            personnel_coords.append([0.0, 0.0])  # Default
                    else:
                        personnel_coords.append([0.0, 0.0])

                    # Extract capacity (use work hours as proxy)
                    max_hours = row.get('Maximum duration to work without resting (hours)', 8)
                    personnel_capacities.append(float(max_hours) * 5)  # Capacity proxy

                    # Skills (simplified)
                    service_id = row.get('Service ID', 0)
                    personnel_skills.append([int(service_id)])

            # Create hybrid format
            hybrid_data = {
                'demands': np.array(demand_amounts) if demand_amounts else np.array([1.0]),
                'demand_coordinates': np.array(demand_coords) if demand_coords else np.array([[0.0, 0.0]]),
                'demand_time_windows': np.array(demand_time_windows) if demand_time_windows else np.array([[8, 18]]),
                'personnel_capacities': np.array(personnel_capacities) if personnel_capacities else np.array([20.0]),
                'personnel_coordinates': np.array(personnel_coords) if personnel_coords else np.array([[0.0, 0.0]]),
                'personnel_skills': np.array(personnel_skills) if personnel_skills else np.array([[0]]),

                # Configuration from settings
                'n_personnel': len(personnel_capacities) if personnel_capacities else 1,
                'n_demands': len(demand_amounts) if demand_amounts else 1,

                # Additional legacy data
                'legacy_metadata': {
                    'services': legacy_data.services.to_dict('records') if not legacy_data.services.empty else [],
                    'settings': legacy_data.settings.to_dict('records') if not legacy_data.settings.empty else [],
                    'depots': legacy_data.depot_points.to_dict('records') if not legacy_data.depot_points.empty else []
                }
            }

            logger.info("Successfully converted legacy data to hybrid format")
            logger.info(f"  - Demands: {hybrid_data['n_demands']}")
            logger.info(f"  - Personnel: {hybrid_data['n_personnel']}")



            return hybrid_data

        except Exception as e:
            logger.error(f"Failed to convert legacy data: {e}")
            raise

    def _parse_time(self, time_str: str) -> float:
        """Parse time string to hour float (e.g., '08:30' -> 8.5)"""

        if pd.isna(time_str) or not time_str:
            return 8.0  # Default start time

        try:
            if ':' in str(time_str):
                hours, minutes = str(time_str).split(':')
                return float(hours) + float(minutes) / 60.0
            else:
                return float(time_str)
        except:
            return 8.0  # Default fallback

    def write_legacy_results(self,
                            solution_data: Dict[str, Any],
                            problem_id: str,
                            legacy_data: LegacyPRSData) -> Dict[str, str]:
        """
        Write results in legacy PS8 compatible format
        """

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = self.outputs_dir / "results" / problem_id
        results_dir.mkdir(parents=True, exist_ok=True)

        saved_files = {}

        try:
            # Main results file (legacy format)
            results_file = results_dir / f"results_{timestamp}.txt"
            self._write_legacy_results_txt(results_file, solution_data, problem_id)
            saved_files["results_txt"] = str(results_file)

            # Route details CSV
            routes_file = results_dir / f"routes_{timestamp}.csv"
            self._write_routes_csv(routes_file, solution_data, legacy_data)
            saved_files["routes_csv"] = str(routes_file)

            # Schedule CSV
            schedule_file = results_dir / f"schedule_{timestamp}.csv"
            self._write_schedule_csv(schedule_file, solution_data, legacy_data)
            saved_files["schedule_csv"] = str(schedule_file)

            # Summary CSV
            summary_file = results_dir / f"summary_{timestamp}.csv"
            self._write_summary_csv(summary_file, solution_data, problem_id)
            saved_files["summary_csv"] = str(summary_file)

            logger.info(f"Legacy results written: {len(saved_files)} files")
            return saved_files

        except Exception as e:
            logger.error(f"Failed to write legacy results: {e}")
            raise

    def _write_legacy_results_txt(self,
                                 file_path: Path,
                                 solution_data: Dict[str, Any],
                                 problem_id: str):
        """Write main results file in legacy text format"""

        with open(file_path, 'w') as f:
            f.write("# PRS Optimization Results (Legacy Format)\n")
            f.write(f"# Problem ID: {problem_id}\n")
            f.write(f"# Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# System: Hybrid PRS Optimization v1.0.0\n\n")

            # Solution status
            feasible = solution_data.get('feasible', False)
            f.write(f"SOLUTION_STATUS: {'FEASIBLE' if feasible else 'INFEASIBLE'}\n")
            f.write(f"EXECUTION_TIME: {solution_data.get('solver_time', 0):.6f}\n")
            f.write(f"TOTAL_DISTANCE: {solution_data.get('total_distance', 0):.6f}\n\n")

            # Objectives
            objectives = solution_data.get('objectives', [])
            f.write("OBJECTIVES:\n")
            for i, obj in enumerate(objectives):
                if obj is None:
                    f.write(f"  obj_{i+1}: inf\n")
                else:
                    f.write(f"  obj_{i+1}: {obj:.6f}\n")
            f.write("\n")

            # Routes
            routes = solution_data.get('routes', [])
            f.write("ROUTES:\n")
            for team_id, route in enumerate(routes):
                valid_route = [loc for loc in route if loc >= 0]
                if len(valid_route) > 1:
                    f.write(f"  team_{team_id}: {' -> '.join(map(str, valid_route))}\n")
                else:
                    f.write(f"  team_{team_id}: no_assignment\n")

    def _write_routes_csv(self,
                         file_path: Path,
                         solution_data: Dict[str, Any],
                         legacy_data: LegacyPRSData):
        """Write route details in CSV format"""

        route_records = []
        routes = solution_data.get('routes', [])

        for team_id, route in enumerate(routes):
            valid_route = [loc for loc in route if loc >= 0]

            for seq_id, location_id in enumerate(valid_route):
                # Get location name from demand points
                location_name = "Unknown"
                if not legacy_data.demand_points.empty:
                    location_row = legacy_data.demand_points[
                        legacy_data.demand_points['ID'] == location_id
                    ]
                    if not location_row.empty:
                        location_name = location_row.iloc[0].get('Name', f'Location_{location_id}')

                route_records.append({
                    'Team_ID': team_id,
                    'Sequence': seq_id,
                    'Location_ID': location_id,
                    'Location_Name': location_name,
                    'Is_Depot': location_id == 0
                })

        # Write to CSV
        if route_records:
            pd.DataFrame(route_records).to_csv(file_path, index=False)
        else:
            # Empty routes
            pd.DataFrame(columns=['Team_ID', 'Sequence', 'Location_ID', 'Location_Name', 'Is_Depot']).to_csv(file_path, index=False)

    def _write_schedule_csv(self,
                           file_path: Path,
                           solution_data: Dict[str, Any],
                           legacy_data: LegacyPRSData):
        """Write schedule details in CSV format"""

        schedule_records = []
        schedules = solution_data.get('schedules', [])

        if len(schedules) > 0:
            for team_id, schedule in enumerate(schedules):
                active_periods = np.where(np.array(schedule) > 0)[0]
                for period in active_periods:
                    schedule_records.append({
                        'Team_ID': team_id,
                        'Time_Period': period,
                        'Start_Hour': period,
                        'End_Hour': period + 1,
                        'Activity': 'SERVICE'
                    })

        # Write to CSV
        if schedule_records:
            pd.DataFrame(schedule_records).to_csv(file_path, index=False)
        else:
            pd.DataFrame(columns=['Team_ID', 'Time_Period', 'Start_Hour', 'End_Hour', 'Activity']).to_csv(file_path, index=False)

    def _write_summary_csv(self,
                          file_path: Path,
                          solution_data: Dict[str, Any],
                          problem_id: str):
        """Write optimization summary in CSV format"""

        summary_record = {
            'Problem_ID': problem_id,
            'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'Status': 'FEASIBLE' if solution_data.get('feasible', False) else 'INFEASIBLE',
            'Execution_Time': solution_data.get('solver_time', 0),
            'Total_Distance': solution_data.get('total_distance', 0),
            'Iterations': solution_data.get('iterations', 0),
            'Objectives': ','.join(map(str, solution_data.get('objectives', []))),
            'Active_Routes': len([r for r in solution_data.get('routes', []) if len([x for x in r if x >= 0]) > 1])
        }

        pd.DataFrame([summary_record]).to_csv(file_path, index=False)

    def list_problem_instances(self) -> List[str]:
        """List available problem instance directories"""

        instances = []

        for item in self.inputs_dir.iterdir():
            if item.is_dir() and not item.name.startswith('.'):
                # Check if directory contains required files
                required_files = ['Demands_iov_dynamic.csv', 'Personnel_iov_dynamic.csv', 'Demand_points_iov.csv']
                if all((item / file).exists() for file in required_files):
                    instances.append(item.name)

        logger.info(f"Found {len(instances)} problem instances")
        return sorted(instances)

    def validate_problem_instance(self, instance_dir: str = None) -> Dict[str, Any]:
        """Validate problem instance data completeness and format"""

        try:
            legacy_data = self.read_legacy_problem_instance(instance_dir)

            validation_results = {
                'valid': True,
                'issues': [],
                'summary': {}
            }

            # Check data completeness
            if legacy_data.demand_points.empty:
                validation_results['issues'].append("Missing demand points data")
                validation_results['valid'] = False

            if legacy_data.demands.empty:
                validation_results['issues'].append("Missing demands data")
                validation_results['valid'] = False

            if legacy_data.personnel.empty:
                validation_results['issues'].append("Missing personnel data")
                validation_results['valid'] = False

            # Data summary
            validation_results['summary'] = {
                'demand_points': len(legacy_data.demand_points),
                'demands': len(legacy_data.demands),
                'personnel': len(legacy_data.personnel),
                'services': len(legacy_data.services) if not legacy_data.services.empty else 0,
                'networks': len(legacy_data.networks) if legacy_data.networks else 0
            }

            return validation_results

        except Exception as e:
            return {
                'valid': False,
                'issues': [f"Validation error: {str(e)}"],
                'summary': {}
            }


def main():
    """Demo of legacy file I/O manager"""

    print("📁 Legacy File I/O Manager Demo")
    print("=" * 50)

    # Initialize manager
    io_manager = LegacyFileIOManager()

    # Read problem instance
    try:
        legacy_data = io_manager.read_legacy_problem_instance()
        print("✅ Successfully read legacy problem instance")

        # Convert to hybrid format
        hybrid_data = io_manager.convert_to_hybrid_format(legacy_data)
        print("✅ Successfully converted to hybrid format")

        # Validate data
        validation = io_manager.validate_problem_instance()
        print(f"✅ Validation: {'PASS' if validation['valid'] else 'FAIL'}")
        print(f"📊 Data summary: {validation['summary']}")

        if validation['issues']:
            print("⚠️  Issues found:")
            for issue in validation['issues']:
                print(f"  - {issue}")

    except Exception as e:
        print(f"❌ Error: {e}")

    print("\n✅ Legacy File I/O Manager demo completed")


if __name__ == "__main__":
    main()