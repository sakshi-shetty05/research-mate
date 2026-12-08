
import os
import requests
import streamlit as st

from datetime import datetime
from dotenv import load_dotenv

from crew import create_report


load_dotenv()

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "llama3.2"
)

OUTPUT_DIR = "output"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="CrewAI Research Workflow",
    page_icon="🤖",
    layout="wide"
)


# -----------------------------------
# SESSION STATE
# -----------------------------------

if "report" not in st.session_state:
    st.session_state.report = None

if "history" not in st.session_state:
    st.session_state.history = []

if "show_review" not in st.session_state:
    st.session_state.show_review = False


# -----------------------------------
# CHECK OLLAMA
# -----------------------------------

def check_ollama():

    try:

        response = requests.get(
            f"{OLLAMA_BASE_URL}/api/tags",
            timeout=5
        )

        if response.status_code != 200:
            return False, "Ollama is not responding correctly."

        models = response.json().get("models", [])

        available_models = [
            model.get("name", "")
            for model in models
        ]

        model_available = any(
            name == OLLAMA_MODEL
            or name.startswith(OLLAMA_MODEL + ":")
            for name in available_models
        )

        if model_available:
            return True, "Ollama connected successfully."

        return False, f"Model {OLLAMA_MODEL} is not installed."

    except requests.exceptions.RequestException:

        return False, "Cannot connect to Ollama."


# -----------------------------------
# SAVE REPORT
# -----------------------------------

def save_report(report):

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    safe_topic = "".join(
        character if character.isalnum() else "_"
        for character in report["topic"]
    )[:50]

    filename = f"{safe_topic}_{timestamp}.md"

    filepath = os.path.join(
        OUTPUT_DIR,
        filename
    )

    with open(filepath, "w", encoding="utf-8") as file:

        file.write(f"# {report['topic']}\n\n")

        file.write("## Final Report\n\n")
        file.write(report["final_report"])

        file.write("\n\n## Reviewer Evaluation\n\n")

        file.write(
            f"**Total Score: {report['review_score']}/100**\n\n"
        )

        for category, details in report["score_breakdown"].items():

            file.write(
                f"### {category}: "
                f"{details['score']}/{details['maximum']}\n\n"
            )

            file.write(
                f"{details['reason']}\n\n"
            )

        file.write("## Strengths\n\n")

        for strength in report["strengths"]:
            file.write(f"- {strength}\n")

        file.write("\n## Improvements\n\n")

        for improvement in report["improvements"]:
            file.write(f"- {improvement}\n")

        file.write("\n## Sources\n\n")

        for source in report["sources"]:

            if source["url"]:
                file.write(
                    f"- [{source['title']}]({source['url']})\n"
                )

    return filepath


# -----------------------------------
# SIDEBAR
# -----------------------------------

st.sidebar.title("🤖 CrewAI Workflow")

page = st.sidebar.radio(
    "Navigation",
    [
        "Generate Report",
        "Report History",
        "About Project"
    ]
)

st.sidebar.divider()

connected, connection_message = check_ollama()

if connected:
    st.sidebar.success(connection_message)
else:
    st.sidebar.warning(connection_message)

st.sidebar.write(f"Model: {OLLAMA_MODEL}")


# ===================================
# GENERATE REPORT PAGE
# ===================================

if page == "Generate Report":

    st.title("Researcher - Writer - Reviewer Workflow")

    st.write(
        "Generate a research report using three AI agents "
        "working together in a sequential workflow."
    )

    st.divider()

    topic = st.text_area(
        "Enter your research topic",
        placeholder="Example: Artificial Intelligence in Healthcare",
        height=100
    )

    generate_button = st.button(
        "🚀 Generate Report",
        type="primary",
        use_container_width=True
    )

    if generate_button:

        if not topic.strip():

            st.warning("Please enter a research topic.")

        elif not connected:

            st.error(
                "Ollama is not connected or the required model is missing."
            )

        else:

            st.session_state.report = None
            st.session_state.show_review = False

            try:

                with st.spinner(
                    "Researcher, Writer and Reviewer agents are working..."
                ):

                    report = create_report(topic.strip())

                    st.session_state.report = report

                    saved_path = save_report(report)

                    st.session_state.history.append({
                        "topic": report["topic"],
                        "score": report["review_score"],
                        "report": report,
                        "saved_path": saved_path
                    })

                st.success("Your report has been generated!")

                st.caption(f"Saved report: {saved_path}")

            except Exception as error:

                st.error("Unable to generate the report.")

                st.exception(error)


    # -----------------------------------
    # DISPLAY FINAL REPORT
    # -----------------------------------

    if st.session_state.report:

        report = st.session_state.report

        st.divider()

        st.subheader("📄 Final Research Report")

        st.markdown(report["final_report"])

        st.download_button(
            label="⬇️ Download Final Report",
            data=report["final_report"],
            file_name="final_report.md",
            mime="text/markdown"
        )

        st.divider()

        # -----------------------------------
        # REVIEW BUTTON
        # -----------------------------------

        st.subheader("📋 Report Evaluation")

        st.write(
            "The Reviewer Agent has already evaluated your report. "
            "Click below if you want to see the evaluation."
        )

        button_label = (
            "Hide Reviewer Report"
            if st.session_state.show_review
            else "Show Reviewer Report"
        )

        if st.button(
            button_label,
            use_container_width=True
        ):

            st.session_state.show_review = (
                not st.session_state.show_review
            )


        # -----------------------------------
        # SHOW REVIEW ONLY AFTER CLICK
        # -----------------------------------

        if st.session_state.show_review:

            st.divider()

            st.subheader("Reviewer Evaluation")

            st.metric(
                "Overall Review Score",
                f"{report['review_score']}/100"
            )

            st.progress(
                report["review_score"] / 100
            )

            st.caption(
                "The total score is calculated from the four evaluation criteria."
            )

            st.subheader("Score Breakdown")

            for category, details in report["score_breakdown"].items():

                st.markdown(
                    f"### {category}: "
                    f"{details['score']}/{details['maximum']}"
                )

                st.write(details["reason"])

                st.progress(
                    details["score"] / details["maximum"]
                )

                st.divider()

            st.subheader("Strengths")

            for strength in report["strengths"]:
                st.success(strength)

            st.subheader("Areas for Improvement")

            for improvement in report["improvements"]:
                st.warning(improvement)

            st.info(
                "The final report displayed above has already been "
                "reviewed and improved by the Reviewer Agent."
            )


# ===================================
# REPORT HISTORY PAGE
# ===================================

elif page == "Report History":

    st.title("📚 Report History")

    st.write("Reports generated during this application session.")

    if st.session_state.history:

        for index, item in enumerate(
            reversed(st.session_state.history),
            1
        ):

            with st.expander(
                f"{index}. {item['topic']} "
                f"| Reviewer Score: {item['score']}/100"
            ):

                st.markdown(
                    item["report"]["final_report"]
                )

                st.download_button(
                    "Download Report",
                    data=item["report"]["final_report"],
                    file_name=f"report_{index}.md",
                    mime="text/markdown",
                    key=f"history_download_{index}"
                )

                if st.button(
                    "Show Reviewer Evaluation",
                    key=f"history_review_{index}"
                ):

                    review = item["report"]

                    st.write(
                        f"Overall Score: {review['review_score']}/100"
                    )

                    for category, details in review["score_breakdown"].items():

                        st.markdown(
                            f"**{category}: "
                            f"{details['score']}/{details['maximum']}**"
                        )

                        st.write(details["reason"])

                    st.write("**Strengths**")

                    for strength in review["strengths"]:
                        st.write(f"- {strength}")

                    st.write("**Improvements**")

                    for improvement in review["improvements"]:
                        st.write(f"- {improvement}")

    else:

        st.info("No reports generated in this session yet.")


# ===================================
# ABOUT PROJECT PAGE
# ===================================

elif page == "About Project":

    st.title("About the Project")

    st.write("""
    This project implements a sequential multi-agent workflow
    using CrewAI and Ollama.

    Three AI agents work together to generate a research report.
    """)

    st.subheader("1. Researcher Agent")

    st.write("""
    Collects information and prepares a research brief.
    """)

    st.subheader("2. Writer Agent")

    st.write("""
    Converts the research brief into a structured report.
    """)

    st.subheader("3. Reviewer Agent")

    st.write("""
    Automatically reviews the report, assigns scores,
    explains its evaluation and improves the final report.

    The user can choose whether to display the review results.
    """)

    st.subheader("Scoring System")

    st.write("""
    - Clarity: 25 marks
    - Completeness: 25 marks
    - Evidence Usage: 30 marks
    - Unsupported Claims Control: 20 marks

    Total: 100 marks
    """)

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - CrewAI
    - Ollama
    - Llama 3.2
    - Streamlit
    - DuckDuckGo Search
    """)
