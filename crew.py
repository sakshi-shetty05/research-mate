
import os
from typing import Optional

from crewai import Agent, Crew, LLM, Process, Task
from ddgs import DDGS
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field


load_dotenv()

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "llama3.2"
)

llm = LLM(
    model=f"ollama/{OLLAMA_MODEL}",
    base_url=OLLAMA_BASE_URL,
    temperature=0.2
)


# -----------------------------------
# REVIEWER STRUCTURED OUTPUT
# -----------------------------------

class ReviewResult(BaseModel):

    model_config = ConfigDict(extra="forbid")

    clarity_score: int = Field(ge=0, le=25)
    clarity_reason: str

    completeness_score: int = Field(ge=0, le=25)
    completeness_reason: str

    evidence_score: int = Field(ge=0, le=30)
    evidence_reason: str

    unsupported_claims_score: int = Field(ge=0, le=20)
    unsupported_claims_reason: str

    strengths: list[str]
    improvements: list[str]

    final_report: str


# -----------------------------------
# WEB SEARCH
# -----------------------------------

def search_web(topic):

    sources = []

    try:
        with DDGS() as ddgs:
            results = ddgs.text(
                topic,
                max_results=6
            )

            for result in results:

                sources.append({
                    "title": result.get("title", "Untitled source"),
                    "url": result.get("href", ""),
                    "summary": result.get("body", "")
                })

    except Exception as error:
        print("Web search error:", error)

    return sources


def format_sources(sources):

    if not sources:
        return "No web sources were retrieved."

    formatted = []

    for index, source in enumerate(sources, 1):

        formatted.append(
            f"""
Source {index}
Title: {source['title']}
URL: {source['url']}
Information: {source['summary']}
"""
        )

    return "\n".join(formatted)


# -----------------------------------
# MAIN REPORT GENERATION
# -----------------------------------

def create_report(topic, progress_callback=None):

    # Step 1: Search for information
    sources = search_web(topic)

    source_material = format_sources(sources)

    # -----------------------------------
    # AGENTS
    # -----------------------------------

    researcher = Agent(
        role="Research Analyst",
        goal=(
            "Research the given topic carefully and prepare "
            "an accurate, organized research brief."
        ),
        backstory=(
            "You are an experienced research analyst. "
            "You identify important facts, concepts, trends "
            "and useful information from available sources."
        ),
        llm=llm,
        verbose=True
    )

    writer = Agent(
        role="Professional Report Writer",
        goal=(
            "Create a clear, detailed and well-structured "
            "report using the research brief."
        ),
        backstory=(
            "You are a professional writer who converts "
            "research into understandable and organized reports."
        ),
        llm=llm,
        verbose=True
    )

    reviewer = Agent(
        role="Report Quality Reviewer",
        goal=(
            "Evaluate the report, assign fair scores, explain "
            "each score and improve the final report."
        ),
        backstory=(
            "You are a strict but fair academic and professional "
            "report reviewer. You check clarity, completeness, "
            "evidence and unsupported claims."
        ),
        llm=llm,
        verbose=True
    )

    # -----------------------------------
    # TASK 1: RESEARCH
    # -----------------------------------

    research_task = Task(
        description="""
        Research the following topic:

        {topic}

        Use the supplied source material:

        {source_material}

        Prepare a research brief containing:

        1. Introduction to the topic
        2. Important concepts
        3. Key facts and findings
        4. Benefits or advantages
        5. Challenges or disadvantages
        6. Examples and applications
        7. Important points for the final report

        Do not invent facts.
        Clearly identify information that is not supported
        by the available source material.
        """,
        expected_output=(
            "A detailed and organized research brief "
            "with important facts and findings."
        ),
        agent=researcher
    )

    # -----------------------------------
    # TASK 2: WRITING
    # -----------------------------------

    writing_task = Task(
        description="""
        Write a complete report on:

        {topic}

        Use the research brief provided by the Researcher Agent.

        The report should contain:

        1. Title
        2. Introduction
        3. Main explanation with suitable headings
        4. Important findings
        5. Benefits and challenges, where relevant
        6. Real-world examples, where supported
        7. Conclusion

        Requirements:

        - Use simple and understandable English.
        - Organize information using headings.
        - Avoid unnecessary repetition.
        - Do not invent statistics or facts.
        - Do not make unsupported claims.
        - Write a complete report, not just an outline.
        """,
        expected_output=(
            "A complete, readable and properly structured "
            "research report in Markdown."
        ),
        agent=writer,
        context=[research_task]
    )

    # -----------------------------------
    # TASK 3: REVIEW
    # -----------------------------------

    review_task = Task(
        description="""
        Review the report created by the Writer Agent.

        Evaluate it using these four criteria:

        1. CLARITY: Score out of 25.
           Check sentence clarity, language and organization.
           Explain why you awarded this score.

        2. COMPLETENESS: Score out of 25.
           Check whether the important parts of the topic
           are explained properly.
           Explain why you awarded this score.

        3. EVIDENCE USAGE: Score out of 30.
           Check whether the report uses relevant and
           reliable supporting information.
           Explain why you awarded this score.

        4. UNSUPPORTED CLAIMS CONTROL: Score out of 20.
           Check whether claims are supported by evidence.
           Give a higher score when unsupported claims
           are successfully avoided.
           Explain why you awarded this score.

        Also provide:

        - Strengths of the report.
        - Specific areas for improvement.
        - A corrected and improved final report.

        Important rules:

        - Scores must be integers.
        - Do not exceed the maximum score for any criterion.
        - Give honest scores. Do not automatically give full marks.
        - Every score must have a meaningful explanation.
        - The final report must preserve accurate information.
        - Do not add invented facts while improving the report.

        Return all fields in the required structured format.
        """,
        expected_output=(
            "A structured review with four scores, explanations, "
            "strengths, improvements and the improved final report."
        ),
        agent=reviewer,
        context=[research_task, writing_task],
        output_pydantic=ReviewResult
    )

    # -----------------------------------
    # SEQUENTIAL CREW
    # -----------------------------------

    crew = Crew(
        agents=[
            researcher,
            writer,
            reviewer
        ],
        tasks=[
            research_task,
            writing_task,
            review_task
        ],
        process=Process.sequential,
        verbose=True
    )

    # Execute all three agents
    result = crew.kickoff(
        inputs={
            "topic": topic,
            "source_material": source_material
        }
    )

    # -----------------------------------
    # EXTRACT TASK OUTPUTS
    # -----------------------------------

    task_outputs = result.tasks_output

    research_brief = str(task_outputs[0].raw)
    draft_report = str(task_outputs[1].raw)

    review = task_outputs[2].pydantic

    if review is None:
        raise ValueError(
            "Reviewer did not return the required structured output. "
            "Please try again."
        )

    # -----------------------------------
    # CALCULATE FINAL SCORE
    # -----------------------------------

    score_breakdown = {

        "Clarity": {
            "score": review.clarity_score,
            "maximum": 25,
            "reason": review.clarity_reason
        },

        "Completeness": {
            "score": review.completeness_score,
            "maximum": 25,
            "reason": review.completeness_reason
        },

        "Evidence Usage": {
            "score": review.evidence_score,
            "maximum": 30,
            "reason": review.evidence_reason
        },

        "Unsupported Claims Control": {
            "score": review.unsupported_claims_score,
            "maximum": 20,
            "reason": review.unsupported_claims_reason
        }
    }

    total_score = sum(
        details["score"]
        for details in score_breakdown.values()
    )

    final_report = review.final_report

    # Add retrieved source links to the report
    if sources:

        final_report += "\n\n## Sources\n\n"

        for source in sources:

            if source["url"]:
                final_report += (
                    f"- [{source['title']}]({source['url']})\n"
                )

    return {
        "topic": topic,
        "research_brief": research_brief,
        "draft_report": draft_report,
        "final_report": final_report,
        "sources": sources,
        "review_score": total_score,
        "score_breakdown": score_breakdown,
        "strengths": review.strengths,
        "improvements": review.improvements
    }
