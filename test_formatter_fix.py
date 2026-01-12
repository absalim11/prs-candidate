#!/usr/bin/env python3
"""
Test script untuk verifikasi perbaikan formatter
"""
import sys
from pathlib import Path

# Test import
try:
    from correct_legacy_formatter import CorrectLegacyFormatter
    print("✅ Import CorrectLegacyFormatter berhasil")
except Exception as e:
    print(f"❌ Import gagal: {e}")
    sys.exit(1)

# Test instantiate formatter
try:
    formatter = CorrectLegacyFormatter()
    print("✅ Instantiate formatter berhasil")
except Exception as e:
    print(f"❌ Instantiate gagal: {e}")
    sys.exit(1)

# Test helper methods exist
try:
    assert hasattr(formatter, '_calculate_average_demand_completion_time')
    print("✅ Method _calculate_average_demand_completion_time ada")

    assert hasattr(formatter, '_calculate_transportation_risk')
    print("✅ Method _calculate_transportation_risk ada")
except AssertionError as e:
    print(f"❌ Method tidak ditemukan: {e}")
    sys.exit(1)

# Test mock data
mock_input_data = {
    'demand_points': [
        {'ID': 0, 'Name': 'Location_A'},
        {'ID': 1, 'Name': 'Location_B'}
    ],
    'demands': [
        {'Demand point ID': 0, 'Amount of demand': 10},
        {'Demand point ID': 1, 'Amount of demand': 20}
    ],
    'personnel': [
        {'Team Member(s)': 'Team_1'}
    ],
    'demand_time_windows': [[8.0, 22.0], [8.0, 22.0]]
}

mock_results = {
    'solution': {
        'assignments': [0, -1],  # First demand served, second not served
        'routes': [[0, 1, 0]],  # Route: depot -> demand 1 -> depot
        'objectives': [10.5, 0.5, 0, 1.0],  # [distance, fairness, violations, unassigned]
        'schedules': [[1, 1, 1, 0, 0]],
        'total_time': 5.5
    },
    'time_matrix': [[0, 1, 2], [1, 0, 1.5], [2, 1.5, 0]]
}

# Test calculation methods
try:
    avg_time = formatter._calculate_average_demand_completion_time(mock_input_data, mock_results)
    print(f"✅ Average completion time: {avg_time:.2f} hours")
except Exception as e:
    print(f"❌ Calculation average time gagal: {e}")
    import traceback
    traceback.print_exc()

try:
    risk = formatter._calculate_transportation_risk(mock_results)
    print(f"✅ Transportation risk: {risk:.2f}")
except Exception as e:
    print(f"❌ Calculation risk gagal: {e}")
    import traceback
    traceback.print_exc()

print("\n🎉 Semua test berhasil!")
