
import json
import sys
from pathlib import Path
from uuid import uuid4

import joblib

# =========================================================
# PROJECT PATHS
# =========================================================

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"

CLASSIFIER_FILE = OUTPUT_DIR / "ticket_classifier.joblib"
RETENTION_FILE = OUTPUT_DIR / "retention_briefs.jsonl"

sys.path.insert(0, str(ROOT_DIR))

from llm_client import call_llm

from src.ticket_extractor import (
    ExtractedTicket,
    extract_subscriber_id,
    extract_amount,
    extract_mobile_number,
    extract_category,
    extract_issue_keywords,
)

from src.policy_rag import (
    build_policy_index,
    retrieve_policy_context,
)


# =========================================================
# LOAD TICKET CLASSIFIER
# =========================================================

def load_ticket_classifier():
    if not CLASSIFIER_FILE.exists():
        raise FileNotFoundError(
            f"Ticket classifier not found: {CLASSIFIER_FILE}\n"
            "Run python src/ticket_classifier.py first."
        )

    return joblib.load(CLASSIFIER_FILE)


# =========================================================
# FEATURE 1: TICKET CLASSIFICATION AND EXTRACTION
# =========================================================

def classify_and_extract_ticket(model, ticket_text):

    predicted_category = model.predict([ticket_text])[0]

    extracted_ticket = ExtractedTicket(
        ticket_id="LIVE-" + uuid4().hex[:8].upper(),
        subscriber_id=extract_subscriber_id(ticket_text),
        recharge_amount_inr=extract_amount(ticket_text),
        mobile_number=extract_mobile_number(ticket_text),
        category=extract_category(ticket_text),
        issue_keywords=extract_issue_keywords(ticket_text),
    )

    print("\n" + "=" * 60)
    print("TICKET CLASSIFICATION")
    print("=" * 60)

    print("Predicted category:", predicted_category)
    print("\nEXTRACTED TICKET DETAILS")

    print(json.dumps(extracted_ticket.model_dump(), indent=4))

    return predicted_category, extracted_ticket


# =========================================================
# FEATURE 2: POLICY QUESTION ANSWERING USING RAG
# =========================================================

POLICY_SYSTEM_PROMPT = """
POLICY ASSISTANT

You are a Tata Play policy assistant.

Answer only using the policy context provided.
Use the context to answer the question accurately.
Do not invent policies, prices, eligibility rules or benefits.

If the answer is not available in the context, say:
I don't have enough information to answer that.

Keep answers clear and concise.
"""


def ask_grounded_policy_question(context, question):
    """Ask the mock LLM a question using retrieved policy context."""

    user_prompt = f"""
CONTEXT:
{context}

QUESTION:
{question}
"""

    return call_llm(
        POLICY_SYSTEM_PROMPT,
        user_prompt,
        max_tokens=300
    )


def answer_policy_question(collection, question):

    print("\nSearching policy documents...")

    chunks = retrieve_policy_context(
        collection,
        question,
        top_k=3
    )

    relevant_chunks = [
        chunk for chunk in chunks
        if chunk.get("distance", 1) < 0.75
    ]

    if not relevant_chunks:
        print("\nAnswer:")
        print("I don't have enough information to answer that.")
        return

    context_parts = []

    for chunk in relevant_chunks:

        source = chunk.get("source", "Unknown policy file")

        document_text = (
            chunk.get("text")
            or chunk.get("document")
            or chunk.get("content")
            or ""
        )

        if document_text:
            context_parts.append(
                f"[{Path(source).name}]\n{document_text}"
            )

    if not context_parts:
        print("\nNo readable policy context was retrieved.")
        return

    context = "\n\n".join(context_parts)

    # Identify questions asking for all retention offers.
    normalized_question = question.lower()

    asks_all_retention_offers = (
        "retention" in normalized_question
        and any(
            phrase in normalized_question
            for phrase in [
                "offer",
                "offers",
                "benefit",
                "benefits",
                "available",
                "high-risk",
                "high risk",
            ]
        )
        and any(
            phrase in normalized_question
            for phrase in [
                "all",
                "what",
                "which",
                "available",
                "high-risk",
                "high risk",
            ]
        )
    )

    if asks_all_retention_offers:

        # Each question deliberately uses the wording in the policy.
        targeted_questions = [
            (
                "What is a High risk subscriber with a tenure of "
                "12 months or more eligible for?"
            ),
            (
                "What is a High risk subscriber with a tenure below "
                "12 months eligible for?"
            ),
            (
                "What does a High risk subscriber with 3 or more "
                "failed recharges in the last six months receive?"
            ),
        ]

        answers = []

        for targeted_question in targeted_questions:

            answer = ask_grounded_policy_question(
                context,
                targeted_question
            ).strip()

            if (
                answer
                and answer != "I don't have enough information to answer that."
                and answer not in answers
            ):
                answers.append(answer)

        if answers:
            final_answer = "\n\n".join(
                f"{index}. {answer}"
                for index, answer in enumerate(answers, start=1)
            )
        else:
            final_answer = (
                "I don't have enough information to answer that."
            )

    else:

        final_answer = ask_grounded_policy_question(
            context,
            question
        )

    print("\n" + "=" * 60)
    print("POLICY ASSISTANT ANSWER")
    print("=" * 60)

    print(final_answer)

    print("\nRetrieved policy sources:")

    displayed_sources = sorted({
        chunk.get("source", "Unknown")
        for chunk in relevant_chunks
    })

    for source in displayed_sources:
        print("-", source)


# =========================================================
# FEATURE 3: RETENTION BRIEF LOOKUP
# =========================================================

def load_retention_briefs():

    if not RETENTION_FILE.exists():
        raise FileNotFoundError(
            f"Retention briefs not found: {RETENTION_FILE}\n"
            "Run python src/retention_brief.py first."
        )

    briefs = {}

    with RETENTION_FILE.open("r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            brief = json.loads(line)

            subscriber_id = brief["subscriber_id"].upper()
            briefs[subscriber_id] = brief

    return briefs


def get_retention_brief(briefs, subscriber_id):

    subscriber_id = subscriber_id.strip().upper()
    brief = briefs.get(subscriber_id)

    print("\n" + "=" * 60)
    print("SUBSCRIBER RETENTION BRIEF")
    print("=" * 60)

    if brief is None:
        print("Subscriber ID not found.")
        return

    print("Subscriber ID:", brief["subscriber_id"])
    print("Risk band:", brief["risk_band"])
    print("Churn probability:", brief["churn_probability"])
    print("Customer segment:", brief["customer_segment"])
    print("Tenure:", brief["tenure_months"], "months")

    print(
        "Failed recharges in last 6 months:",
        brief["failed_recharges_6m"]
    )

    print("Monthly recharge: ₹", brief["monthly_recharge_inr"])

    print(
        "Estimated monthly revenue at risk: ₹",
        brief["estimated_monthly_revenue_at_risk"]
    )

    print("Closure request:", brief["closure_request_logged"])
    print("Retention eligible:", brief["retention_eligible"])

    print("\nRecommended action:")
    print(brief["recommended_action"])

    print("\nPolicy source:")
    print(brief["policy_source"])


# =========================================================
# MAIN APPLICATION
# =========================================================

def main():

    print("=" * 60)
    print("TATA PLAY SUBSCRIBER RETENTION & SUPPORT COPILOT")
    print("=" * 60)

    print("\nLoading ticket classifier...")
    ticket_model = load_ticket_classifier()
    print("Ticket classifier loaded successfully.")

    print("\nLoading retention briefs...")
    retention_briefs = load_retention_briefs()

    print(
        f"{len(retention_briefs)} retention briefs loaded successfully."
    )

    print("\nLoading policy knowledge base...")
    _, policy_collection = build_policy_index()
    print("Policy knowledge base loaded successfully.")

    while True:

        print("\n" + "=" * 60)
        print("MAIN MENU")
        print("=" * 60)

        print("1. Classify and extract a customer ticket")
        print("2. Ask a question about company policies")
        print("3. View a subscriber retention brief")
        print("4. Exit")

        choice = input("\nEnter your choice (1-4): ").strip()

        if choice == "1":

            ticket_text = input(
                "\nEnter customer ticket text:\n"
            ).strip()

            if not ticket_text:
                print("Ticket text cannot be empty.")
                continue

            try:
                classify_and_extract_ticket(
                    ticket_model,
                    ticket_text
                )
            except Exception as error:
                print("Ticket processing failed:", error)

        elif choice == "2":

            question = input(
                "\nEnter your policy question:\n"
            ).strip()

            if not question:
                print("Question cannot be empty.")
                continue

            try:
                answer_policy_question(
                    policy_collection,
                    question
                )
            except Exception as error:
                print("Policy question failed:", error)

        elif choice == "3":

            subscriber_id = input(
                "\nEnter subscriber ID (example: TP00038): "
            ).strip()

            if not subscriber_id:
                print("Subscriber ID cannot be empty.")
                continue

            get_retention_brief(
                retention_briefs,
                subscriber_id
            )

        elif choice == "4":

            print("\nThank you for using Tata Play Copilot!")
            break

        else:
            print(
                "\nInvalid choice. Please enter 1, 2, 3 or 4."
            )


# =========================================================
# APPLICATION ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()
