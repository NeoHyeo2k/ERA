from __future__ import annotations

import pandas as pd


def generate_recommendations(employee: pd.Series, top_factors: pd.DataFrame, population: pd.DataFrame) -> list[dict]:
    factor_set = set(top_factors["feature"].astype(str).tolist())
    recommendations = []

    def add(priority: str, title: str, rationale: str, action: str, owner: str, horizon: str):
        recommendations.append(
            {
                "priority": priority,
                "title": title,
                "rationale": rationale,
                "action": action,
                "owner": owner,
                "horizon": horizon,
            }
        )

    if "OverTime" in factor_set or employee.get("OverTime") == "Yes":
        add(
            "High",
            "Reduce sustained overtime exposure",
            "The employee is assigned overtime, which is one of the strongest attrition signals in this dataset.",
            "Review workload, rebalance recurring after-hours tasks, and agree on a two-week recovery plan with the manager.",
            "HR Business Partner + Direct Manager",
            "0-30 days",
        )

    if "JobSatisfaction" in factor_set or employee.get("JobSatisfaction", 4) <= 2:
        add(
            "High",
            "Run a retention conversation focused on role fit",
            "Low job satisfaction can indicate role mismatch, limited autonomy, or unmanaged manager friction.",
            "Schedule a structured stay interview and document two role changes the employee would value most.",
            "Direct Manager",
            "0-14 days",
        )

    if "EnvironmentSatisfaction" in factor_set or employee.get("EnvironmentSatisfaction", 4) <= 2:
        add(
            "Medium",
            "Improve team environment signals",
            "Environment satisfaction is below the desired range or appears as a top model driver.",
            "Identify local pain points around team process, manager support, workplace setup, or collaboration load.",
            "People Operations",
            "30-60 days",
        )

    if "WorkLifeBalance" in factor_set or employee.get("WorkLifeBalance", 4) <= 2:
        add(
            "High",
            "Create a work-life balance intervention",
            "The employee has signs of poor balance, which often compounds overtime and satisfaction risks.",
            "Offer schedule flexibility, reset meeting load, and check in weekly until the balance score improves.",
            "Direct Manager",
            "0-30 days",
        )

    role_median_income = population.loc[
        population["JobRole"] == employee.get("JobRole"), "MonthlyIncome"
    ].median()
    if "MonthlyIncome" in factor_set or employee.get("MonthlyIncome", role_median_income) < role_median_income:
        add(
            "Medium",
            "Check compensation position against role peers",
            "Monthly income is below or close to the peer median for this role, which can increase external offer risk.",
            "Benchmark compensation, review recent performance, and prepare an adjustment or non-cash retention package where justified.",
            "Compensation Team",
            "30-90 days",
        )

    if "YearsSinceLastPromotion" in factor_set or employee.get("YearsSinceLastPromotion", 0) >= 3:
        add(
            "Medium",
            "Clarify career progression",
            "Long time since promotion can signal limited growth prospects.",
            "Create a promotion-readiness plan with target competencies, sponsor support, and a review checkpoint.",
            "Direct Manager + HR Business Partner",
            "60-120 days",
        )

    if "TrainingTimesLastYear" in factor_set or employee.get("TrainingTimesLastYear", 3) <= 1:
        add(
            "Medium",
            "Increase development investment",
            "Low recent training can weaken engagement and internal mobility.",
            "Assign a relevant learning path and pair it with a stretch project that is visible to leadership.",
            "Learning and Development",
            "30-90 days",
        )

    if "DistanceFromHome" in factor_set or employee.get("DistanceFromHome", 0) >= 12:
        add(
            "Low",
            "Address commute friction",
            "Distance from home is elevated or appears as a model driver.",
            "Offer hybrid scheduling, commute support, or site flexibility where the role allows it.",
            "People Operations",
            "30-60 days",
        )

    if not recommendations:
        add(
            "Low",
            "Maintain engagement with light-touch monitoring",
            "No urgent individual intervention emerged from the top risk factors.",
            "Keep the employee in normal engagement routines and revisit risk after the next survey or manager update.",
            "Direct Manager",
            "60-90 days",
        )

    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    return sorted(recommendations, key=lambda item: priority_order[item["priority"]])[:5]

