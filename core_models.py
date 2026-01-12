
from dataclasses import dataclass
from pathlib import Path
from typing import List

@dataclass
class PRSConfig:
    """Configuration matching original C++ Parameters class"""

    # Problem dimensions (from C++ Parameters.h)
    n_personnel: int = 10           # n_p in C++
    n_demands: int = 50            # n_i in C++
    n_periods: int = 24            # Time periods
    n_objectives: int = 4          # number_of_objectives in C++

    # Algorithm parameters (from C++ tabu.cpp and Parameters.cpp)
    max_iterations: int = 1000     # tabu_max_iterations
    tabu_tenure: int = 10          # tabu_tenure_length
    population_size: int = 50      # population_size

    # Multi-objective weights (from C++ objective.cpp)
    objective_weights: List[float] = None

    # Convergence parameters (from C++ candidate_solution.cpp)
    convergence_tolerance: float = 1e-6
    max_time_minutes: int = 60

    # File I/O settings (backward compatibility)
    input_directory: str = "."
    output_directory: str = "./Outputs"

    def __post_init__(self):
        if self.objective_weights is None:
            self.objective_weights = [1.0] * self.n_objectives

        # Ensure directories exist
        Path(self.input_directory).mkdir(parents=True, exist_ok=True)
        Path(self.output_directory).mkdir(parents=True, exist_ok=True)
