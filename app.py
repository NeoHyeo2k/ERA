import pandas as pd
import plotly.express as px
import streamlit as st

from utils.config import HIGH_RISK_THRESHOLD, RISK_COLORS
from utils.state import get_model_bundle, get_scored_data, refresh_artifacts
from utils.ui import configure_page, page_header, sidebar_brand


configure_page("Executive Dashboard")
sidebar_brand()

if st.sidebar.button("Retrain model", use_container_width=True):
    refresh_artifacts()
    with st.spinner("Training Random Forest model and refreshing risk scores..."):
        scored = get_scored_data(force_train=True)
else:
    with st.spinner("Loading employee risk intelligence..."):
        scored = get_scored_data()

bundle = get_model_bundle()
metrics = bundle.metadata.get("metrics", {})

st.sidebar.markdown("### Model")
st.sidebar.caption("Random Forest classifier with one-hot categorical preprocessing and scaled numeric features.")
st.sidebar.metric("ROC AUC", metrics.get("roc_auc", "n/a"))
st.sidebar.metric("F1 Score", metrics.get("f1", "n/a"))

page_header(
    "Executive Dashboard",
    "A business-facing view of workforce attrition exposure, risk concentration, and priority employee segments.",
)

actual_attrition_rate = (scored["Attrition"].eq("Yes").mean() * 100).round(1)
high_risk_count = int(scored["AttritionProbability"].ge(HIGH_RISK_THRESHOLD).sum())
average_risk = (scored["AttritionProbability"].mean() * 100).round(1)
overtime_attrition = (
    scored.loc[scored["OverTime"].eq("Yes"), "Attrition"].eq("Yes").mean() * 100
).round(1)

kpi_1, kpi_2, kpi_3, kpi_4 = st.columns(4)
kpi_1.metric("Historical Attrition Rate", f"{actual_attrition_rate}%")
kpi_2.metric("High-Risk Employees", f"{high_risk_count:,}")
kpi_3.metric("Average Predicted Risk", f"{average_risk}%")
kpi_4.metric("Overtime Attrition Rate", f"{overtime_attrition}%")

st.divider()

chart_left, chart_right = st.columns((1.15, 0.85))

department_risk = (
    scored.groupby("Department", as_index=False)
    .agg(
        AverageRisk=("AttritionProbability", "mean"),
        Employees=("EmployeeNumber", "count"),
        HighRisk=("RiskLevel", lambda values: int((values == "High").sum())),
    )
    .sort_values("AverageRisk", ascending=False)
)
department_risk["AverageRiskPct"] = department_risk["AverageRisk"] * 100

fig_department = px.bar(
    department_risk,
    x="Department",
    y="AverageRiskPct",
    color="HighRisk",
    text=department_risk["AverageRiskPct"].round(1).astype(str) + "%",
    color_continuous_scale=["#dbeafe", "#1455d9"],
    labels={"AverageRiskPct": "Average predicted attrition risk (%)", "HighRisk": "High-risk employees"},
    title="Department-Level Risk Concentration",
)
fig_department.update_layout(height=390, margin=dict(l=10, r=10, t=55, b=10), coloraxis_showscale=False)
fig_department.update_traces(textposition="outside", marker_line_width=0)
chart_left.plotly_chart(fig_department, use_container_width=True)

overtime_risk = (
    scored.groupby("OverTime", as_index=False)
    .agg(
        AverageRisk=("AttritionProbability", "mean"),
        ActualAttrition=("Attrition", lambda values: values.eq("Yes").mean()),
        Employees=("EmployeeNumber", "count"),
    )
)
overtime_long = overtime_risk.melt(
    id_vars=["OverTime", "Employees"],
    value_vars=["AverageRisk", "ActualAttrition"],
    var_name="Metric",
    value_name="Rate",
)
overtime_long["RatePct"] = overtime_long["Rate"] * 100
overtime_long["Metric"] = overtime_long["Metric"].replace(
    {"AverageRisk": "Predicted risk", "ActualAttrition": "Historical attrition"}
)

fig_overtime = px.bar(
    overtime_long,
    x="OverTime",
    y="RatePct",
    color="Metric",
    barmode="group",
    text=overtime_long["RatePct"].round(1).astype(str) + "%",
    color_discrete_map={"Predicted risk": "#1455d9", "Historical attrition": "#b54708"},
    labels={"RatePct": "Rate (%)", "OverTime": "Overtime"},
    title="Overtime Risk Signal",
)
fig_overtime.update_layout(height=390, margin=dict(l=10, r=10, t=55, b=10), legend_title_text="")
fig_overtime.update_traces(textposition="outside", marker_line_width=0)
chart_right.plotly_chart(fig_overtime, use_container_width=True)

satisfaction_counts = (
    scored.groupby(["JobSatisfaction", "RiskLevel"], as_index=False)
    .size()
    .rename(columns={"size": "Employees"})
)
satisfaction_counts["JobSatisfaction"] = satisfaction_counts["JobSatisfaction"].astype(str)

fig_satisfaction = px.bar(
    satisfaction_counts,
    x="JobSatisfaction",
    y="Employees",
    color="RiskLevel",
    color_discrete_map=RISK_COLORS,
    category_orders={"RiskLevel": ["High", "Medium", "Low"], "JobSatisfaction": ["1", "2", "3", "4"]},
    labels={"JobSatisfaction": "Job satisfaction score", "Employees": "Employees"},
    title="Job Satisfaction Distribution by Risk Level",
)
fig_satisfaction.update_layout(height=360, margin=dict(l=10, r=10, t=55, b=10), legend_title_text="Risk")
fig_satisfaction.update_traces(marker_line_width=0)
st.plotly_chart(fig_satisfaction, use_container_width=True)

st.markdown("### Priority Risk Table")
table_filters = st.columns((0.8, 0.8, 0.8, 1.2))
departments = ["All"] + sorted(scored["Department"].unique().tolist())
risk_levels = ["All", "High", "Medium", "Low"]
overtime_options = ["All"] + sorted(scored["OverTime"].unique().tolist())

selected_department = table_filters[0].selectbox("Department", departments)
selected_risk = table_filters[1].selectbox("Risk level", risk_levels)
selected_overtime = table_filters[2].selectbox("Overtime", overtime_options)
min_probability = table_filters[3].slider("Minimum predicted risk", 0, 100, 0, 5)

filtered = scored.copy()
if selected_department != "All":
    filtered = filtered[filtered["Department"] == selected_department]
if selected_risk != "All":
    filtered = filtered[filtered["RiskLevel"] == selected_risk]
if selected_overtime != "All":
    filtered = filtered[filtered["OverTime"] == selected_overtime]
filtered = filtered[filtered["RiskScore"] >= min_probability]

display_columns = [
    "EmployeeNumber",
    "Department",
    "JobRole",
    "OverTime",
    "JobSatisfaction",
    "WorkLifeBalance",
    "MonthlyIncome",
    "RiskScore",
    "RiskLevel",
    "Attrition",
]
priority_table = filtered[display_columns].sort_values("RiskScore", ascending=False)
st.dataframe(
    priority_table,
    use_container_width=True,
    hide_index=True,
    column_config={
        "RiskScore": st.column_config.ProgressColumn(
            "Predicted Risk",
            min_value=0,
            max_value=100,
            format="%.1f%%",
        ),
        "Attrition": "Historical Attrition",
    },
)

csv = priority_table.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download filtered risk list",
    data=csv,
    file_name="era_employee_risk_list.csv",
    mime="text/csv",
)

