import streamlit as st

from utils.data import format_employee_label
from utils.explain import explain_employee
from utils.recommendations import generate_recommendations
from utils.state import get_model_bundle, get_scored_data
from utils.ui import configure_page, page_header, priority_badge, risk_badge, sidebar_brand


configure_page("AI Recommendation")
sidebar_brand()

with st.spinner("Preparing recommendation engine..."):
    scored = get_scored_data()
    bundle = get_model_bundle()

page_header(
    "AI Recommendation",
    "Translate attrition risk drivers into practical HR interventions for a selected employee.",
)

sorted_employees = scored.sort_values("RiskScore", ascending=False).reset_index(drop=True)
employee_options = {
    format_employee_label(row): int(row["EmployeeNumber"]) for _, row in sorted_employees.iterrows()
}

session_employee = st.session_state.get("selected_employee_number")
option_values = list(employee_options.values())
default_index = option_values.index(session_employee) if session_employee in option_values else 0

selected_label = st.selectbox("Select employee", list(employee_options.keys()), index=default_index)
employee_number = employee_options[selected_label]
employee_row = scored[scored["EmployeeNumber"] == employee_number].iloc[0]
employee_frame = employee_row.to_frame().T

st.session_state["selected_employee_number"] = employee_number

summary_cols = st.columns(4)
summary_cols[0].metric("Employee", f"#{int(employee_row['EmployeeNumber'])}")
summary_cols[1].metric("Predicted Risk", f"{employee_row['RiskScore']:.1f}%")
summary_cols[2].metric("Department", employee_row["Department"])
summary_cols[3].metric("Overtime", employee_row["OverTime"])
risk_badge(employee_row["RiskLevel"])

with st.spinner("Identifying risk factors and generating interventions..."):
    explanation = explain_employee(employee_frame, bundle, max_factors=8)
    recommendations = generate_recommendations(employee_row, explanation, scored)
explanation_method = explanation["method"].iloc[0] if "method" in explanation.columns and not explanation.empty else "Model explanation"

st.markdown("### Top Risk Drivers")
st.caption(f"Explanation method: {explanation_method}")
drivers = explanation.head(5)
driver_cols = st.columns(len(drivers))
for column, (_, row) in zip(driver_cols, drivers.iterrows()):
    column.metric(row["factor"], row["direction"])

st.markdown("### Recommended Intervention Plan")
for item in recommendations:
    st.markdown(
        f"""
        <div class="recommendation">
            <div>{priority_badge(item["priority"])}</div>
            <h4>{item["title"]}</h4>
            <p><strong>Why it matters:</strong> {item["rationale"]}</p>
            <p><strong>Action:</strong> {item["action"]}</p>
            <p><strong>Owner:</strong> {item["owner"]} &nbsp; <strong>Timing:</strong> {item["horizon"]}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.warning(
    "Use these suggestions as manager and HR decision support. Review fairness, policy, and employee context before taking action."
)
