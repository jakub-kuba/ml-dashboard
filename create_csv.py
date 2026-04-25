import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

random.seed(42)
np.random.seed(42)


# CONFIG
departments = ['IT', 'Sales', 'Finance', 'HR', 'Operations',
               'Marketing', 'Logistics', 'Legal', 'R&D', 'Product']

position_levels = ['Junior', 'Regular', 'Senior', 'Expert', 'Contractor', 'Intern']

countries_cities = {
    'Poland': ['Warsaw', 'Krakow'],
    'Germany': ['Berlin', 'Munich'],
    'USA': ['New York', 'San Francisco'],
    'India': ['Bangalore', 'Mumbai'],
    'UK': ['London'],
    'France': ['Paris'],
    'Spain': ['Madrid'],
    'Netherlands': ['Amsterdam'],
    'Sweden': ['Stockholm'],
    'Canada': ['Toronto']
}

work_modes = ['On-site', 'Hybrid', 'Remote']
employment_types = ['Replacement', 'New Headcount']

replacement_types = ['Maternity leave', 'Employee departure', 'Temporary project']
recruitment_reasons = ['Team growth', 'Employee departure', 'New project', 'Headcount increase', 'Maternity cover']
recruitment_types = ['Internal', 'External', 'Internal/External']
medical_exams = ['Yes', 'No']

statuses = ['Hired', 'In progress', 'Cancelled']
status_weights = [0.75, 0.15, 0.10]

# EFFECTS
position_effect = {
    'Intern': -20,
    'Contractor': -25,
    'Junior': 0,
    'Regular': 10,
    'Senior': 20,
    'Expert': 30
}

department_effect = {
    'Sales': -10,
    'Marketing': -5,
    'HR': 0,
    'Operations': 5,
    'Finance': 10,
    'IT': 10,
    'Product': 8,
    'Logistics': 5,
    'R&D': 15,
    'Legal': 20
}

country_effect = {
    'USA': -5,
    'UK': 0,
    'Germany': 10,
    'France': 5,
    'Poland': 5,
    'Spain': 0,
    'Netherlands': 3,
    'Sweden': 5,
    'Canada': -2,
    'India': 15
}

# GENERATOR
def generate_dataset(n_rows=80000):

    data = []

    start_date = datetime(2023, 1, 1)
    end_date = datetime(2025, 12, 31)
    date_range = (end_date - start_date).days

    for i in range(1, n_rows + 1):

        dept = random.choice(departments)
        pos = random.choice(position_levels)
        country = random.choice(list(countries_cities.keys()))
        city = random.choice(countries_cities[country])

        emp_type = random.choice(employment_types)
        status = random.choices(statuses, weights=status_weights)[0]

        submission = start_date + timedelta(days=random.randint(0, date_range))

        # REAL PROCESS (GROUND TRUTH)
        base_duration = 45

        duration = (
            base_duration
            + position_effect[pos]
            + department_effect[dept]
            + country_effect[country]
            + np.random.normal(0, 12)
        )

        duration = max(5, duration)

        actual_start = submission + timedelta(days=int(duration))

        # HUMAN ESTIMATE
        human_bias = np.random.normal(-10, 18)

        estimated_start = submission + timedelta(
            days=int(duration + human_bias)
        )

        # STATUS LOGIC
        if status != 'Hired':
            actual_start = None

        # LEAVER (UNCHANGED LOGIC)
        leaver_date = None
        if emp_type == 'Replacement':
            leaver_date = submission + timedelta(days=random.randint(5, 90))

        # OUTLIERS (UNCHANGED)
        if random.random() < 0.008:
            actual_start = submission - timedelta(days=random.randint(1, 30))

        if random.random() < 0.03 and actual_start is not None:
            actual_start = actual_start + timedelta(days=random.randint(90, 180))

        # FULL ROW (COMPATIBLE Z TWOIM PIPELINEM)
        data.append({
            'ID': i,
            'Department': dept,
            'Employment Type': emp_type,
            'Country': country,
            'City': city,
            'Work Mode': random.choice(work_modes),
            'Request Status': status,

            'Offer Accepted': random.choice(['Yes', 'No', 'No data']),

            'Replacement Type': random.choice(replacement_types) if emp_type == 'Replacement' else None,
            'Recruitment Reason': random.choice(recruitment_reasons),
            'Position Level': pos,
            'Number of Approval Levels': random.randint(1, 5),
            'Recruitment Type': random.choice(recruitment_types),
            'Medical Exams Required': random.choice(medical_exams),

            'Leaver Departure Date': leaver_date,
            'Submission Date': submission,
            'Estimated Start Date': estimated_start,
            'Actual Start Date': actual_start
        })

    return pd.DataFrame(data)


# RUN
df = generate_dataset(80000)

df.to_csv("files/source_report.csv", index=False)

print("\nDone.")