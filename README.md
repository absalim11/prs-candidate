# PRS Replacement - Candidate

## Personnel Routing and Scheduling System

A modern replacement for the traditional PRS (Personnel Routing and Scheduling) system with enhanced performance and features.

---

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Optional: Install OR-Tools for advanced routing
pip install ortools>=9.7.2996
```

### Running the API Server

```bash
# Start API server
python hybrid_prs_system.py

# Access API documentation at: http://localhost:8000/docs
```

### Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build

# API available at: http://localhost:8000
```

---

## 📋 Available Features

### System Status & Info

#### Get API Root
- **Method**: GET
- **URL**: `http://localhost:8000/`
- **Description**: API root endpoint with basic information and navigation links.

#### Get API Status
- **Method**: GET
- **URL**: `http://localhost:8000/api/v1/status`
- **Description**: Get system status and capabilities including GPU acceleration, OR-Tools availability, and JAX compilation status.
- **Expected Response**:
```json
{
    "status": "running",
    "version": "1.0.0",
    "capabilities": {
        "gpu_acceleration": true,
        "ortools_routing": true,
        "jax_compilation": true
    }
}
```

### Case Management

#### Validate Specific Case
- **Method**: GET
- **URL**: `http://localhost:8000/api/v1/cases/validate/{case_id}`
- **Description**: Validates a case to check:
  - Complete CSV files
  - Valid data format
  - Data consistency
- **Example**: `http://localhost:8000/api/v1/cases/validate/NTB_42`
- **Expected Response**:
```json
{
    "case_id": "NTB_42",
    "valid": true,
    "issues": [],
    "summary": {
        "demands_count": 100,
        "personnel_count": 20,
        "periods": 10
    }
}
```

#### Optimize Single Case (Background)
- **Method**: POST
- **URL**: `http://localhost:8000/api/v1/cases/optimize`
- **Request Body**:
```json
{
    "case_id": "NTB_42",
    "config_override": null
}
```
- **Description**: Main endpoint for optimization with:
  - Multi-period simulation (10 days)
  - Background processing (non-blocking)
  - Daily output: `demand_status_solution0_day{0-9}.csv`
  - Complete metrics: avg_completion_time, transportation_risk, fairness
  - Time estimation based on problem size
- **Expected Response**:
```json
{
    "status": "accepted",
    "case_id": "NTB_42",
    "message": "Optimization started in background",
    "estimated_completion_time_seconds": 45.5
}
```

#### Get Case Results
- **Method**: GET
- **URL**: `http://localhost:8000/api/v1/cases/results/{case_id}?result_format=json`
- **Description**: Get list of optimization result files for a specific case.
- **Expected Response**:
```json
{
    "case_id": "NTB_42",
    "results_found": true,
    "files": [
        {
            "filename": "demand_status_solution0_day0.csv",
            "size_bytes": 12345,
            "modified": "2025-10-09T10:30:00Z"
        }
    ]
}
```

#### Delete Case Results
- **Method**: DELETE
- **URL**: `http://localhost:8000/api/v1/cases/results/{case_id}`
- **Warning**: Cannot be undone
- **Description**: Delete all optimization result files for a specific case.
- **Expected Response**:
```json
{
    "status": "deleted",
    "case_id": "NTB_42",
    "deleted_files_count": 45,
    "deleted_files": ["file1.csv", "file2.csv"],
    "timestamp": "2025-10-09T10:30:00Z"
}
```

---

## 📁 Input/Output Structure

### Input Directory Structure
```
Inputs/
├── {case_id}/
│   ├── demands.csv
│   ├── personnel.csv
│   └── config.json
```

### Output Directory Structure
```
Outputs/
└── results/
    └── {case_id}/
        ├── demand_status_solution0_day0.csv
        ├── demand_status_solution0_day1.csv
        ├── ...
        ├── personnel_status_solution0_day0.csv
        ├── routes_and_schedules_solution0_day0_personnel0.csv
        ├── overall_solution_info.csv
        ├── solution_info_per_day_solution0.csv
        ├── prs_info.json
        └── value_paths_0.csv
```

---

## 🛠️ Development

### Running Tests

```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/test_formatter_fix.py
```

## 📊 Monitoring and Checking Running Processes

### Check System Status
- **Method**: GET
- **URL**: `http://localhost:8000/api/v1/status`
- **Description**: Get system status and capabilities including GPU acceleration, OR-Tools availability, and JAX compilation status.

### Understanding Background Tasks
The system uses FastAPI's BackgroundTasks to handle optimization jobs asynchronously. When you submit an optimization job via the `/api/v1/cases/optimize` endpoint, it runs in the background and doesn't block the API response.

### Monitor Current Activity
Currently, the system doesn't have a dedicated endpoint to list running processes, but you can monitor activity by:
1. Checking the status endpoint to see if the system is running
2. Looking at the log files in the `Outputs/logs/` directory
3. Monitoring the results directory `Outputs/results/{case_id}/` to see if files are being created/updated

### Process Information
- Background tasks are handled by FastAPI's BackgroundTasks
- Each optimization runs in a separate thread
- Results are saved to `./Outputs/results/{case_id}/` when complete
- The system supports concurrent optimizations for different cases

## 🤝 Acknowledgments

**Google JAX Team** for the high-performance JIT compilation framework
**Google OR-Tools Team** for the specialized routing optimization algorithms
**CuPy Development Team** for GPU acceleration capabilities
**Original PRS C++ Implementation** authors for the mathematical foundation

---

## 📄 License

This project is licensed under the MIT License.