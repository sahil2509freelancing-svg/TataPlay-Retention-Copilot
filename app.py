import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from copilot import (
    load_ticket_classifier,
    load_retention_briefs,
    classify_and_extract_ticket,
    answer_policy_question,
    get_retention_brief,
    build_policy_index,
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Tata Play | Retention Copilot",
    page_icon="📺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM STYLING
# =========================================================

st.markdown("""
<style>
    .stApp {
        background-color: #f5f7fb;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .main-header {
        background: linear-gradient(120deg, #102b63, #1769aa);
        padding: 28px;
        border-radius: 14px;
        color: white;
        margin-bottom: 25px;
    }

    .main-header h1 {
        color: white;
        margin-bottom: 5px;
    }

    .main-header p {
        color: #e5efff;
        font-size: 16px;
        margin-bottom: 0;
    }

    .section-header {
        color: #17345f;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e4e9f2;
    }

    .footer {
        text-align: center;
        color: #7b8494;
        font-size: 12px;
        margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD PROJECT RESOURCES
# =========================================================

@st.cache_resource(show_spinner=False)
def load_resources():

    ticket_model = load_ticket_classifier()
    retention_briefs = load_retention_briefs()

    _, policy_collection = build_policy_index()

    return ticket_model, retention_briefs, policy_collection


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="main-header">
    <h1>📺 TATA PLAY</h1>
    <h2>Subscriber Retention & Support Copilot</h2>
    <p>Intelligent customer support, policy assistance and churn retention dashboard</p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# LOAD APPLICATION
# =========================================================

try:
    with st.spinner("Loading machine learning models and policy knowledge base..."):
        ticket_model, retention_briefs, policy_collection = load_resources()

except Exception as error:
    st.error(f"Application initialization failed: {error}")
    st.info(
        "Check that the project dependencies, model files and policy documents "
        "are available."
    )
    st.stop()


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("📺 Tata Play Copilot")
st.sidebar.caption("Customer Intelligence Platform")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Ticket Classification",
        "Policy Assistant",
        "Retention Brief",
    ],
)

st.sidebar.divider()

st.sidebar.success("All application components loaded")

st.sidebar.metric(
    "Subscriber Records",
    f"{len(retention_briefs):,}"
)

st.sidebar.caption("Powered by Python, Machine Learning and RAG")


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.subheader("Welcome to the Copilot Dashboard")

    st.write(
        "Use the navigation menu to classify customer complaints, "
        "extract ticket details, ask policy questions and review "
        "subscriber retention recommendations."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Retention Briefs", f"{len(retention_briefs):,}")

    with col2:
        st.metric("Policy Documents", "5")

    with col3:
        st.metric("Support Features", "4")

    st.divider()

    st.subheader("Available Modules")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🎫 Ticket Classification")
        st.write(
            "Automatically predict customer ticket categories "
            "and extract important ticket information."
        )

        st.markdown("### 📚 Policy Assistant")
        st.write(
            "Ask questions about company policies and receive "
            "answers grounded in retrieved policy documents."
        )

    with col2:
        st.markdown("### 👥 Retention Brief")
        st.write(
            "Review subscriber churn risk, customer segments "
            "and recommended retention actions."
        )

        st.markdown("### 🧠 Machine Learning")
        st.write(
            "Use the existing trained classification and "
            "retention models."
        )


# =========================================================
# TICKET CLASSIFICATION
# =========================================================

elif page == "Ticket Classification":

    st.subheader("🎫 Customer Ticket Classification")

    st.write(
        "Enter a customer complaint below. The system will "
        "predict its category and extract relevant information."
    )

    ticket_text = st.text_area(
        "Customer complaint",
        placeholder=(
            "Example: My Tata Play account TP00038 has no signal "
            "since yesterday. I restarted my set-top box, but the "
            "problem is still not fixed."
        ),
        height=160,
    )

    if st.button("Classify Ticket", type="primary"):

        if not ticket_text.strip():
            st.warning("Please enter a customer complaint.")

        else:
            try:
                with st.spinner("Analyzing customer ticket..."):

                    predicted_category, extracted_ticket = (
                        classify_and_extract_ticket(
                            ticket_model,
                            ticket_text.strip()
                        )
                    )

                st.success("Ticket processed successfully!")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Predicted Category", predicted_category)

                with col2:
                    st.metric(
                        "Generated Ticket ID",
                        extracted_ticket.ticket_id
                    )

                st.subheader("Extracted Ticket Information")

                st.json(extracted_ticket.model_dump())

            except Exception as error:
                st.error(f"Ticket processing failed: {error}")


# =========================================================
# POLICY ASSISTANT
# =========================================================

elif page == "Policy Assistant":

    st.subheader("📚 Tata Play Policy Assistant")

    st.write(
        "Ask a question about cancellation, recharge, refunds, "
        "plan changes, technical support or retention offers."
    )

    question = st.text_area(
        "Enter your policy question",
        placeholder=(
            "Example: What retention offers are available "
            "for high-risk subscribers?"
        ),
        height=110,
    )

    if st.button("Ask Policy Assistant", type="primary"):

        if not question.strip():
            st.warning("Please enter a policy question.")

        else:
            try:
                import io
                from contextlib import redirect_stdout

                output = io.StringIO()

                with st.spinner("Searching policy documents..."):

                    with redirect_stdout(output):
                        answer_policy_question(
                            policy_collection,
                            question.strip()
                        )

                result = output.getvalue()

                st.subheader("Policy Assistant Response")

                if result.strip():
                    st.text(result)
                else:
                    st.info("No answer was generated.")

            except Exception as error:
                st.error(f"Policy question failed: {error}")


# =========================================================
# RETENTION BRIEF
# =========================================================

elif page == "Retention Brief":

    st.subheader("👥 Subscriber Retention Intelligence")

    st.write(
        "Enter a subscriber ID to view their churn risk, "
        "customer segment and recommended retention action."
    )

    subscriber_id = st.text_input(
        "Subscriber ID",
        placeholder="Example: TP00038"
    )

    if st.button("View Retention Brief", type="primary"):

        if not subscriber_id.strip():
            st.warning("Please enter a subscriber ID.")

        else:
            brief = retention_briefs.get(
                subscriber_id.strip().upper()
            )

            if brief is None:
                st.error("Subscriber ID not found.")

            else:
                st.success("Subscriber record found!")

                st.markdown("### Subscriber Overview")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Subscriber ID",
                        brief["subscriber_id"]
                    )

                with col2:
                    st.metric(
                        "Risk Band",
                        brief["risk_band"]
                    )

                with col3:
                    probability = float(
                        brief["churn_probability"]
                    )

                    st.metric(
                        "Churn Probability",
                        f"{probability:.2%}"
                    )

                st.divider()

                st.markdown("### Customer Information")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Customer Segment",
                        brief["customer_segment"]
                    )

                with col2:
                    st.metric(
                        "Tenure",
                        f'{brief["tenure_months"]} months'
                    )

                with col3:
                    st.metric(
                        "Monthly Recharge",
                        f'₹{float(brief["monthly_recharge_inr"]):,.2f}'
                    )

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Failed Recharges (6 months)",
                        brief["failed_recharges_6m"]
                    )

                with col2:
                    st.metric(
                        "Monthly Revenue at Risk",
                        f'₹{float(brief["estimated_monthly_revenue_at_risk"]):,.2f}'
                    )

                st.divider()

                st.markdown("### Retention Recommendation")

                st.info(brief["recommended_action"])

                col1, col2 = st.columns(2)

                with col1:
                    st.write("**Retention Eligible**")
                    st.write(
                        "Yes" if brief["retention_eligible"] else "No"
                    )

                with col2:
                    st.write("**Closure Request Logged**")
                    st.write(
                        "Yes" if brief["closure_request_logged"] else "No"
                    )

                st.caption(
                    f'Policy source: {brief["policy_source"]}'
                )


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    Tata Play Subscriber Retention & Support Copilot
    <br>
    Academic project using synthetic data. Not an official Tata Play application.
</div>
""", unsafe_allow_html=True)
