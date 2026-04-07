"""
HR Attrition Analytics — Dataset Generator
Modeled on IBM HR Analytics Dataset
Author: Munish Kumar
"""
import pandas as pd
import numpy as np

np.random.seed(42)
n = 14000

departments   = ['Sales','Research & Development','Human Resources',
                 'Finance','Engineering','Marketing','Operations']
dept_weights  = [0.22,0.30,0.08,0.10,0.15,0.08,0.07]

job_roles = {
    'Sales':               ['Sales Executive','Sales Representative','Manager'],
    'Research & Development':['Research Scientist','Laboratory Technician','Research Director','Healthcare Representative'],
    'Human Resources':     ['Human Resources','HR Manager','HR Executive'],
    'Finance':             ['Finance Analyst','Senior Finance Analyst','Finance Manager'],
    'Engineering':         ['Software Engineer','Senior Engineer','Engineering Manager','Tech Lead'],
    'Marketing':           ['Marketing Analyst','Marketing Manager','Brand Specialist'],
    'Operations':          ['Operations Analyst','Operations Manager','Process Specialist'],
}

education_fields = ['Life Sciences','Medical','Marketing','Technical Degree',
                    'Human Resources','Other']
business_travel  = ['Non-Travel','Travel_Rarely','Travel_Frequently']
travel_weights   = [0.25, 0.55, 0.20]

dept_arr = np.random.choice(departments, n, p=dept_weights)
role_arr = [np.random.choice(job_roles[d]) for d in dept_arr]

age         = np.random.randint(18, 61, n)
gender      = np.random.choice(['Male','Female'], n, p=[0.60,0.40])
marital     = np.random.choice(['Single','Married','Divorced'], n, p=[0.32,0.52,0.16])
edu         = np.random.choice([1,2,3,4,5], n, p=[0.12,0.19,0.38,0.25,0.06])
edu_field   = np.random.choice(education_fields, n, p=[0.30,0.20,0.15,0.20,0.08,0.07])
travel      = np.random.choice(business_travel, n, p=travel_weights)
distance    = np.random.randint(1, 30, n)
overtime    = np.random.choice(['Yes','No'], n, p=[0.28,0.72])

years_at_co = np.random.randint(0, 31, n)
years_role  = np.clip(np.random.randint(0, years_at_co+1, n), 0, years_at_co)
years_mgr   = np.clip(np.random.randint(0, years_at_co+1, n), 0, years_at_co)
years_promo = np.clip(np.random.randint(0, years_role+1, n), 0, years_role)
num_co      = np.random.randint(0, 10, n)
training    = np.random.randint(0, 7, n)

job_sat     = np.random.choice([1,2,3,4], n, p=[0.18,0.20,0.32,0.30])
env_sat     = np.random.choice([1,2,3,4], n, p=[0.15,0.20,0.35,0.30])
rel_sat     = np.random.choice([1,2,3,4], n, p=[0.12,0.18,0.38,0.32])
work_life   = np.random.choice([1,2,3,4], n, p=[0.10,0.22,0.40,0.28])
job_involve = np.random.choice([1,2,3,4], n, p=[0.08,0.20,0.42,0.30])
perf_rating = np.random.choice([1,2,3,4], n, p=[0.01,0.03,0.72,0.24])

# Salary based on dept + years + education
base_salary = {
    'Sales':22000,'Research & Development':28000,'Human Resources':20000,
    'Finance':30000,'Engineering':35000,'Marketing':25000,'Operations':22000
}
monthly_income = np.array([
    int(base_salary[d] * (1 + edu[i]*0.15) * (1 + years_at_co[i]*0.02)
        * np.random.uniform(0.85, 1.15))
    for i, d in enumerate(dept_arr)
])
salary_hike = np.random.randint(10, 26, n)

stock_option = np.random.choice([0,1,2,3], n, p=[0.40,0.35,0.15,0.10])

# ── Attrition Model ───────────────────────────────────────────────────────────
attrition_prob = (
    0.04
    + 0.18 * (overtime == 'Yes')
    + 0.12 * (job_sat <= 2)
    + 0.10 * (years_promo >= 4)
    + 0.08 * (travel == 'Travel_Frequently')
    + 0.06 * (work_life <= 2)
    + 0.06 * (num_co >= 5)
    + 0.05 * (distance >= 20)
    + 0.05 * (monthly_income < 25000)
    - 0.08 * (years_at_co >= 10)
    - 0.06 * (stock_option >= 2)
    - 0.05 * (job_involve >= 3)
    + 0.04 * (marital == 'Single')
    - 0.04 * (env_sat >= 3)
    + np.random.normal(0, 0.04, n)
)
attrition_prob = np.clip(attrition_prob, 0.02, 0.80)
attrition      = np.random.binomial(1, attrition_prob, n)

df = pd.DataFrame({
    'EmployeeID':             [f'EMP-{str(i+1).zfill(5)}' for i in range(n)],
    'Age':                    age,
    'Gender':                 gender,
    'MaritalStatus':          marital,
    'Department':             dept_arr,
    'JobRole':                role_arr,
    'Education':              edu,
    'EducationField':         edu_field,
    'BusinessTravel':         travel,
    'DistanceFromHome':       distance,
    'OverTime':               overtime,
    'MonthlyIncome':          monthly_income,
    'PercentSalaryHike':      salary_hike,
    'StockOptionLevel':       stock_option,
    'YearsAtCompany':         years_at_co,
    'YearsInCurrentRole':     years_role,
    'YearsSinceLastPromotion':years_promo,
    'YearsWithCurrManager':   years_mgr,
    'NumCompaniesWorked':     num_co,
    'TrainingTimesLastYear':  training,
    'JobSatisfaction':        job_sat,
    'EnvironmentSatisfaction':env_sat,
    'RelationshipSatisfaction':rel_sat,
    'WorkLifeBalance':        work_life,
    'JobInvolvement':         job_involve,
    'PerformanceRating':      perf_rating,
    'Attrition':              attrition,
    'AttritionLabel':         ['Yes' if a else 'No' for a in attrition],
})

df.to_csv('/home/claude/projects/hr_attrition/data/hr_attrition.csv', index=False)
print(f"✅ Dataset: {len(df):,} employees")
print(f"   Attrition Rate: {df['Attrition'].mean()*100:.1f}%")
print(f"   Departments: {df['Department'].nunique()} | Roles: {df['JobRole'].nunique()}")
print(f"   Avg Monthly Income: ₹{df['MonthlyIncome'].mean():,.0f}")
print(f"   Overtime Workers: {(df['OverTime']=='Yes').mean()*100:.1f}%")
