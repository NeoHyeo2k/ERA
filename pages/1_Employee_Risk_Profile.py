import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data import format_employee_label
from utils.explain import explain_employee
from utils.state import get_model_bundle, get_scored_data
from utils.ui import configure_page, page_header, risk_badge, sidebar_brand


configure_page("Employee Risk Profile")
sidebar_brand()

with st.spinner("Loading employee profile..."):
    scored = get_scored_data()
    bundle = get_model_bundle()

page_header(
    "Employee Risk Profile",
    "Inspect one employee at a time with model probability, HR context, and explainable risk drivers.",
)

sorted_employees = scored.sort_values("RiskScore", ascending=False).reset_index(drop=True)
employee_options = {
    format_employee_label(row): int(row["EmployeeNumber"]) for _, row in sorted_employees.iterrows()
}

default_index = 0
selected_label = st.selectbox("Select employee", list(employee_options.keys()), index=default_index)
employee_number = employee_options[selected_label]
employee_row = scored[scored["EmployeeNumber"] == employee_number].iloc[0]
employee_frame = employee_row.to_frame().T

st.session_state["selected_employee_number"] = employee_number

probability = float(employee_row["AttritionProbability"])
profile_left, profile_right = st.columns((0.9, 1.1))

with profile_left:
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "font": {"size": 36}},
            title={"text": "Predicted Attrition Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#1455d9"},
                "steps": [
                    {"range": [0, 30], "color": "#dcfce7"},
                    {"range": [30, 55], "color": "#fef3c7"},
                    {"range": [55, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#b42318", "width": 4},
                    "thickness": 0.75,
                    "value": 55,
                },
            },
        )
    )
    fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=55, b=10))
    st.plotly_chart(fig_gauge, use_container_width=True)
    risk_badge(employee_row["RiskLevel"])

with profile_right:
    st.markdown("### Employee Context")
    info_cols = st.columns(3)
    info_cols[0].metric("Department", employee_row["Department"])
    info_cols[1].metric("Job Role", employee_row["JobRole"])
    info_cols[2].metric("Overtime", employee_row["OverTime"])
    info_cols = st.columns(3)
    info_cols[0].metric("Monthly Income", f"${int(employee_row['MonthlyIncome']):,}")
    info_cols[1].metric("Job Satisfaction", int(employee_row["JobSatisfaction"]))
    info_cols[2].metric("Years at Company", int(employee_row["YearsAtCompany"]))
    st.caption(
        f"Historical attrition label in dataset: {employee_row['Attrition']}. "
        "The model score is a decision-support signal, not a final HR decision."
    )

st.divider()

with st.spinner("Calculating model explanation..."):
    explanation = explain_employee(employee_frame, bundle, max_factors=8)
explanation_method = explanation["method"].iloc[0] if "method" in explanation.columns and not explanation.empty else "Model explanation"

explain_left, explain_right = st.columns((1.1, 0.9))

with explain_left:
    chart_df = explanation.sort_values("contribution")
    fig_explanation = px.bar(
        chart_df,
        x="contribution",
        y="factor",
        orientation="h",
        color="direction",
        color_discrete_map={"Increases risk": "#b42318", "Lowers risk": "#027a48"},
        labels={"contribution": "Contribution to attrition risk", "factor": ""},
        title="Top Contributing Factors",
    )
    fig_explanation.update_layout(height=430, margin=dict(l=10, r=10, t=55, b=10), legend_title_text="")
    fig_explanation.update_traces(marker_line_width=0)
    st.plotly_chart(fig_explanation, use_container_width=True)

with explain_right:
    st.markdown("### Factor Detail")
    factor_table = explanation[["factor", "direction", "contribution"]].copy()
    factor_table["contribution"] = factor_table["contribution"].round(4)
    st.dataframe(
        factor_table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "factor": "Factor",
            "direction": "Direction",
            "contribution": st.column_config.NumberColumn("Contribution", format="%.4f"),
        },
    )
    st.info(
        f"Explanation method: {explanation_method}. Positive values push the Random Forest prediction "
        "toward attrition risk. Negative values reduce the predicted risk for this employee."
    )
