
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from copilot import (
    load_ticket_classifier,
    load_retention_briefs,
    classify_and_extract_ticket,
    answer_policy_question,
    get_retention_brief,
)

from src.policy_rag import build_policy_index


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Tata Play Retention & Support Copilot",
    page_icon="📺",
    layout="wide",
)


# --------------------------------------------------
# DATA PATHS
# --------------------------------------------------

SUBSCRIBERS_PATH = ROOT_DIR / "data" / "clean" / "subscribers_clean.csv"
PLANS_PATH = ROOT_DIR / "data" / "clean" / "plans.csv"
RECHARGES_PATH = ROOT_DIR / "data" / "clean" / "recharges_clean.csv"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_subscriber_data():

    subscribers = pd.read_csv(SUBSCRIBERS_PATH)
    plans = pd.read_csv(PLANS_PATH)
    recharges = pd.read_csv(RECHARGES_PATH)

    return subscribers, plans, recharges


@st.cache_resource
def load_resources():

    ticket_classifier = load_ticket_classifier()
    retention_briefs = load_retention_briefs()

    # Build and load the policy retrieval index.
    _, policy_collection = build_policy_index()

    return (
        ticket_classifier,
        retention_briefs,
        policy_collection,
    )


subscribers, plans, recharges = load_subscriber_data()

(
    ticket_classifier,
    retention_briefs,
    policy_collection,
) = load_resources()


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def format_currency(value):

    if value is None or pd.isna(value):
        return "N/A"

    return f"₹{float(value):,.2f}"


def format_yes_no(value):

    if value is None or pd.isna(value):
        return "N/A"

    if isinstance(value, str):
        return (
            "Yes"
            if value.strip().lower() in ("yes", "true", "1")
            else "No"
        )

    return "Yes" if bool(value) else "No"


def get_retention_data(subscriber_id):

    if isinstance(retention_briefs, dict):
        return retention_briefs.get(subscriber_id)

    if isinstance(retention_briefs, list):

        for brief in retention_briefs:

            if brief.get("subscriber_id") == subscriber_id:
                return brief

    return None


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("📺 Tata Play Copilot")
st.sidebar.caption("Subscriber Retention & Support")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Subscriber Search",
        "Ticket Classification",
        "Policy Assistant",
        "Retention Brief",
    ],
)

st.sidebar.divider()

st.sidebar.caption(
    "Built using Machine Learning, NLP and RAG"
)


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.title(
        "📺 Tata Play Subscriber Retention & Support Copilot"
    )

    st.markdown(
        """
        An intelligent customer support and subscriber retention
        platform built using machine learning, NLP and policy retrieval.
        """
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Subscribers",
        f"{len(subscribers):,}",
    )

    col2.metric(
        "Support Features",
        "5",
    )

    col3.metric(
        "Total Recharge Records",
        f"{len(recharges):,}",
    )

    col4.metric(
        "Available Plans",
        f"{len(plans):,}",
    )

    st.divider()

    st.subheader("Available Features")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            ### 🔎 Subscriber Search

            Search for subscribers using their subscriber ID
            and view their complete customer profile.

            ### 🎫 Ticket Classification

            Automatically classify customer complaints
            and extract important ticket information.

            ### 📚 Policy Assistant

            Ask questions about customer policies and
            retrieve relevant policy information.
            """
        )

    with col2:

        st.markdown(
            """
            ### 📊 Retention Brief

            View churn risk, customer segments and
            recommended retention actions.

            ### 📈 Subscriber Analytics

            Explore subscriber information and
            customer-related metrics.
            """
        )

    st.divider()

    st.subheader("Subscriber Data Preview")

    st.dataframe(
        subscribers.head(10),
        use_container_width=True,
    )


# --------------------------------------------------
# SUBSCRIBER SEARCH
# --------------------------------------------------

elif page == "Subscriber Search":

    st.title(
        "🔎 Subscriber Search & Customer Profile"
    )

    st.write(
        "Search using a subscriber ID to retrieve the complete "
        "subscriber profile, recharge history and retention insights."
    )

    st.divider()

    search_query = st.text_input(
        "Enter Subscriber ID",
        placeholder="Example: TP00056",
    ).strip().upper()

    if search_query:

        all_ids = (
            subscribers["subscriber_id"]
            .astype(str)
            .str.upper()
        )

        # First check for an exact subscriber ID.
        exact_matches = subscribers[
            all_ids == search_query
        ]

        # If there is no exact match, search by prefix.
        if not exact_matches.empty:

            matching_subscribers = exact_matches

        else:

            matching_subscribers = subscribers[
                all_ids.str.startswith(
                    search_query,
                    na=False,
                )
            ]

        if matching_subscribers.empty:

            st.warning(
                "No matching subscribers found."
            )

        else:

            st.success(
                f"{len(matching_subscribers)} matching "
                "subscriber(s) found."
            )

            matching_ids = (
                matching_subscribers["subscriber_id"]
                .astype(str)
                .tolist()
            )

            selected_subscriber_id = st.selectbox(
                "Select a subscriber",
                options=matching_ids,
                key="selected_subscriber_id",
            )

            if selected_subscriber_id:

                subscriber_row = subscribers[
                    subscribers["subscriber_id"].astype(str)
                    == selected_subscriber_id
                ].iloc[0]

                subscriber = subscriber_row.to_dict()

                # Retrieve subscription plan.
                plan_matches = plans[
                    plans["plan_id"].astype(str)
                    == str(subscriber.get("plan_id"))
                ]

                plan = (
                    plan_matches.iloc[0].to_dict()
                    if not plan_matches.empty
                    else {}
                )

                # Retrieve recharge history.
                subscriber_recharges = recharges[
                    recharges["subscriber_id"].astype(str)
                    == selected_subscriber_id
                ].copy()

                if not subscriber_recharges.empty:

                    subscriber_recharges["recharge_date"] = (
                        pd.to_datetime(
                            subscriber_recharges["recharge_date"],
                            errors="coerce",
                        )
                    )

                    subscriber_recharges = (
                        subscriber_recharges.sort_values(
                            "recharge_date",
                            ascending=False,
                        )
                    )

                st.divider()

                st.header(
                    f"👤 Customer Profile: {selected_subscriber_id}"
                )

                # 1. PERSONAL INFORMATION

                st.subheader(
                    "1. Personal Information"
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Subscriber ID",
                    subscriber.get("subscriber_id", "N/A"),
                )

                col2.metric(
                    "Age",
                    subscriber.get("age", "N/A"),
                )

                col3.metric(
                    "City",
                    subscriber.get("city", "N/A"),
                )

                st.divider()

                # 2. SUBSCRIPTION DETAILS

                st.subheader(
                    "2. Subscription Details"
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Plan ID",
                    subscriber.get("plan_id", "N/A"),
                )

                col2.metric(
                    "Plan Name",
                    plan.get("plan_name", "N/A"),
                )

                col3.metric(
                    "Tenure",
                    f"{subscriber.get('tenure_months', 'N/A')} months",
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Add-on Packs",
                    subscriber.get("add_on_count", "N/A"),
                )

                col2.metric(
                    "Monthly Plan Price",
                    format_currency(
                        plan.get(
                            "monthly_price_inr",
                            float("nan"),
                        )
                    ),
                )

                col3.metric(
                    "Channel Count",
                    plan.get("channel_count", "N/A"),
                )

                st.write(
                    "**HD Included:**",
                    format_yes_no(
                        plan.get("hd_included")
                    ),
                )

                st.divider()

                # 3. PAYMENT AND ACCOUNT DETAILS

                st.subheader(
                    "3. Payment & Account Details"
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Monthly Recharge",
                    format_currency(
                        subscriber.get("monthly_recharge_inr")
                    ),
                )

                col2.metric(
                    "Payment Mode",
                    subscriber.get("payment_mode", "N/A"),
                )

                col3.metric(
                    "Next Cycle Recharge",
                    format_currency(
                        subscriber.get("next_cycle_recharge_inr")
                    ),
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Auto Renewal",
                    format_yes_no(
                        subscriber.get("auto_renew")
                    ),
                )

                col2.metric(
                    "Closure Request",
                    format_yes_no(
                        subscriber.get("closure_request_logged")
                    ),
                )

                st.divider()

                # 4. VIEWING BEHAVIOUR

                st.subheader(
                    "4. Viewing Behaviour"
                )

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Hours Watched / Week",
                    subscriber.get(
                        "hours_watched_per_week",
                        "N/A",
                    ),
                )

                col2.metric(
                    "HD Hours / Week",
                    subscriber.get(
                        "hd_hours_per_week",
                        "N/A",
                    ),
                )

                col3.metric(
                    "Sports Hours / Week",
                    subscriber.get(
                        "sports_hours_per_week",
                        "N/A",
                    ),
                )

                col4.metric(
                    "Channels Watched",
                    subscriber.get(
                        "channels_watched",
                        "N/A",
                    ),
                )

                st.divider()

                # 5. CUSTOMER SUPPORT INFORMATION

                st.subheader(
                    "5. Customer Support Information"
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Support Calls (Last 90 Days)",
                    subscriber.get(
                        "support_calls_90d",
                        "N/A",
                    ),
                )

                churn_status = (
                    "Churned"
                    if str(subscriber.get("churned")).lower()
                    in ("1", "true", "yes")
                    else "Not Churned"
                )

                col2.metric(
                    "Historical Churn Status",
                    churn_status,
                )

                st.divider()

                # 6. RECHARGE HISTORY

                st.subheader(
                    "6. Recharge History"
                )

                if subscriber_recharges.empty:

                    st.info(
                        "No recharge transactions found "
                        "for this subscriber."
                    )

                else:

                    recharge_count = len(
                        subscriber_recharges
                    )

                    successful_count = (
                        subscriber_recharges["status"]
                        .astype(str)
                        .str.lower()
                        .eq("success")
                        .sum()
                    )

                    failed_count = (
                        subscriber_recharges["status"]
                        .astype(str)
                        .str.lower()
                        .eq("failed")
                        .sum()
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Transactions",
                        recharge_count,
                    )

                    col2.metric(
                        "Successful Recharges",
                        int(successful_count),
                    )

                    col3.metric(
                        "Failed Recharges",
                        int(failed_count),
                    )

                    st.dataframe(
                        subscriber_recharges,
                        use_container_width=True,
                        hide_index=True,
                    )

                st.divider()

                # 7. RETENTION AND CHURN INTELLIGENCE

                st.subheader(
                    "7. Retention & Churn Intelligence"
                )

                brief = get_retention_data(
                    selected_subscriber_id
                )

                if brief:

                    risk_band = brief.get(
                        "risk_band",
                        "N/A",
                    )

                    probability = brief.get(
                        "churn_probability"
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Churn Risk",
                        risk_band,
                    )

                    if probability is not None:

                        col2.metric(
                            "Churn Probability",
                            f"{float(probability) * 100:.2f}%",
                        )

                    else:

                        col2.metric(
                            "Churn Probability",
                            "N/A",
                        )

                    col3.metric(
                        "Customer Segment",
                        brief.get(
                            "customer_segment",
                            "N/A",
                        ),
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Failed Recharges (6 Months)",
                        brief.get(
                            "failed_recharges_6m",
                            "N/A",
                        ),
                    )

                    col2.metric(
                        "Monthly Revenue at Risk",
                        format_currency(
                            brief.get(
                                "estimated_monthly_revenue_at_risk"
                            )
                        ),
                    )

                    col3.metric(
                        "Retention Eligible",
                        format_yes_no(
                            brief.get("retention_eligible")
                        ),
                    )

                    st.markdown(
                        "**Recommended Retention Action**"
                    )

                    st.info(
                        brief.get(
                            "recommended_action",
                            "No recommendation available.",
                        )
                    )

                    st.caption(
                        "Policy Source: "
                        + str(
                            brief.get(
                                "policy_source",
                                "N/A",
                            )
                        )
                    )

                else:

                    st.info(
                        "No retention intelligence is available "
                        "for this subscriber."
                    )

                st.divider()

                # COMPLETE CUSTOMER RECORD

                with st.expander(
                    "View Complete Raw Subscriber Record"
                ):

                    st.json(subscriber)


# --------------------------------------------------
# TICKET CLASSIFICATION
# --------------------------------------------------

elif page == "Ticket Classification":

    st.title(
        "🎫 Customer Ticket Classification"
    )

    st.write(
        "Enter a customer complaint to classify the ticket "
        "and extract important information."
    )

    complaint = st.text_area(
        "Customer Complaint",
        placeholder=(
            "Example: My subscriber ID is TP00001. "
            "I recharged Rs. 399 but my TV is showing no signal."
        ),
        height=150,
    )

    if st.button(
        "Classify Ticket",
        type="primary",
    ):

        if not complaint.strip():

            st.warning(
                "Please enter a customer complaint."
            )

        else:

            with st.spinner(
                "Analyzing customer complaint..."
            ):

                result = classify_and_extract_ticket(
                    ticket_classifier,
                    complaint,
                )

            st.subheader(
                "Classification Result"
            )

            if isinstance(result, dict):

                for key, value in result.items():

                    st.write(
                        f"**{key.replace('_', ' ').title()}:** {value}"
                    )

            else:

                st.write(result)


# --------------------------------------------------
# POLICY ASSISTANT
# --------------------------------------------------

elif page == "Policy Assistant":

    st.title(
        "📚 Customer Policy Assistant"
    )

    st.write(
        "Ask questions about subscriber policies, "
        "recharge rules and retention offers."
    )

    question = st.text_area(
        "Enter your policy question",
        placeholder=(
            "Example: What retention action should be taken "
            "for a high-risk subscriber?"
        ),
        height=120,
    )

    if st.button(
        "Get Policy Answer",
        type="primary",
    ):

        if not question.strip():

            st.warning(
                "Please enter a question."
            )

        else:

            with st.spinner(
                "Searching policy documents..."
            ):

                answer = answer_policy_question(
                    policy_collection,
                    question,
                )

            st.subheader(
                "Policy Answer"
            )

            st.write(answer)


# --------------------------------------------------
# RETENTION BRIEF
# --------------------------------------------------

elif page == "Retention Brief":

    st.title(
        "📊 Subscriber Retention Brief"
    )

    st.write(
        "Generate a retention recommendation using a subscriber ID."
    )

    subscriber_id = st.text_input(
        "Enter Subscriber ID",
        placeholder="Example: TP00038",
        key="retention_subscriber_id",
    ).strip().upper()

    if st.button(
        "Generate Retention Brief",
        type="primary",
    ):

        if not subscriber_id:

            st.warning(
                "Please enter a subscriber ID."
            )

        else:

            matching = subscribers[
                subscribers["subscriber_id"].astype(str).str.upper()
                == subscriber_id
            ]

            if matching.empty:

                st.error(
                    "Subscriber ID not found."
                )

            else:

                with st.spinner(
                    "Generating retention brief..."
                ):

                    brief = get_retention_brief(
                        retention_briefs,
                        subscriber_id,
                    )

                st.subheader(
                    "Retention Recommendation"
                )

                if isinstance(brief, dict):

                    for key, value in brief.items():

                        st.write(
                            f"**{key.replace('_', ' ').title()}:** {value}"
                        )

                elif brief is None:

                    st.warning(
                        "The retention brief function returned no data. "
                        "Check the return statement in copilot.py."
                    )

                else:

                    st.write(brief)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.sidebar.divider()

st.sidebar.caption(
    "Tata Play Subscriber Retention & Support Copilot"
)

st.sidebar.caption(
    "Machine Learning | NLP | RAG | Streamlit"
)
