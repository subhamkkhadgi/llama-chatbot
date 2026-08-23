"""Explicit, reproducible retrieval-evaluation dataset (copied project only).

Question set is fixed and hand-written against the documents currently
indexed in Qdrant (verified 2026-08-18):

    merged project.pdf
    0355493_IndustrialTrainingReport_IND60308.pdf
    SRS document by team IRIS.pdf
    Web Application Project Proposal.pdf
    Subham_khadgi_CV.pdf

No question is generated dynamically.  expected_keywords are grounded in
content observed in real retrievals of these documents.  A few entries carry a
verify note; the evaluation run itself checks them (expected_chunk_found) and
any dataset adjustment is reported.

Fields per case:
    id                 unique identifier
    category           document_specific | content_specific | wording_variation |
                       generic | follow_up | ambiguous | out_of_topic
    question           exact user question (no dynamic generation)
    follow_up          prior user message for conversational retrieval, or None
    expected_document  intended filename, or None for ambiguous/out-of-topic
    valid_documents    extra documents considered acceptable (ambiguous cases)
    expected_keywords  terms that must appear in a retrieved chunk for
                       expected chunk found = YES (empty => UNKNOWN)
    ambiguous          True for intentionally ambiguous questions
    out_of_topic       True for unrelated questions

NOTE: the CV email-address question from the plan was REPLACED with
ds_cv_degree (degree is explicitly present on the CV summary).
"""

from __future__ import annotations

from typing import Any

SRS = "SRS document by team IRIS.pdf"
WEB = "Web Application Project Proposal.pdf"
CV = "Subham_khadgi_CV.pdf"
INDUSTRIAL = "0355493_IndustrialTrainingReport_IND60308.pdf"
MERGED = "merged project.pdf"


def _case(
    id_: str,
    category: str,
    question: str,
    *,
    expected_document: str | None,
    expected_keywords: list[str] | None = None,
    follow_up: str | None = None,
    valid_documents: list[str] | None = None,
    ambiguous: bool = False,
    out_of_topic: bool = False,
) -> dict[str, Any]:
    return {
        "id": id_,
        "category": category,
        "question": question,
        "follow_up": follow_up,
        "expected_document": expected_document,
        "valid_documents": valid_documents or [],
        "expected_keywords": expected_keywords or [],
        "ambiguous": ambiguous,
        "out_of_topic": out_of_topic,
    }


CASES: list[dict[str, Any]] = [
    # 1. Document-specific
    _case("ds_srs_purpose", "document_specific",
          "According to the SRS document by team IRIS, what is the system about?",
          expected_document=SRS, expected_keywords=["Teacher Evaluation"]),
    _case("ds_srs_std", "document_specific",
          "According to the SRS document by team IRIS, which SRS standard does it reference?",
          expected_document=SRS, expected_keywords=["IEEE830"]),
    _case("ds_web_tech", "document_specific",
          "According to the Web Application Project Proposal, what technologies are used?",
          expected_document=WEB, expected_keywords=["HTML", "JavaScript", "MySQL"]),
    _case("ds_web_name", "document_specific",
          "According to the Web Application Project Proposal, what is the platform called?",
          expected_document=WEB, expected_keywords=["Outdoor Gear Hub"]),
    _case("ds_indi_where", "document_specific",
          "According to the Industrial Training Report, where did the training take place?",
          expected_document=INDUSTRIAL, expected_keywords=["Unic Digital Solution"]),
    # REPLACED the planned CV email question (too brittle); degree is on the CV summary.
    _case("ds_cv_degree", "document_specific",
          "According to Subham Khadgi's CV, what degree did he complete?",
          expected_document=CV,
          expected_keywords=["Bachelor of Computer Science", "BCS"]),
    # 2. Content-specific
    _case("cs_srs_safe3", "content_specific",
          "The SRS labels requirements as SAFE; what does SAFE-3 cover?",
          expected_document=SRS, expected_keywords=["disaster recovery"]),
    _case("cs_cv_langs", "content_specific",
          "What programming languages does Subham Khadgi list on his CV?",
          expected_document=CV, expected_keywords=["Python", "JavaScript"]),
    _case("cs_web_objective", "content_specific",
          "What is the main objective of the web project?",
          expected_document=WEB, expected_keywords=["renting"]),
    _case("cs_indi_role", "content_specific",
          "What role did the trainee aim to work as after the training?",
          expected_document=INDUSTRIAL, expected_keywords=["frontend developer"]),
    _case("cs_cv_project", "content_specific",
          "Name one project listed on Subham Khadgi's CV.",
          expected_document=CV, expected_keywords=["Weather", "QR Code", "To-Do"]),
    _case("cs_tes_where", "content_specific",
          "Which document describes the Teacher Evaluation System?",
          expected_document=SRS, expected_keywords=["Teacher Evaluation"]),
    # 3. Wording variations (same underlying question, same doc)
    _case("var_tech_1", "wording_variation",
          "What frontend technologies are used in the Web Application Project Proposal?",
          expected_document=WEB, expected_keywords=["HTML", "JavaScript"]),
    _case("var_tech_2", "wording_variation",
          "Which frontend technologies does the Web project use?",
          expected_document=WEB, expected_keywords=["HTML", "JavaScript"]),
    _case("var_tech_3", "wording_variation",
          "What technologies is the front end of the project built with?",
          expected_document=WEB, expected_keywords=["HTML", "JavaScript"]),
    _case("var_tech_4", "wording_variation",
          "What frontend stack is mentioned in the project proposal?",
          expected_document=WEB, expected_keywords=["HTML", "JavaScript"]),
    # 4. Generic but well-defined
    _case("gen_scale", "generic",
          "Does the system support more students and teachers without a loss in performance?",
          expected_document=SRS, expected_keywords=["students"]),
    _case("gen_outdoor", "generic",
          "What is the Outdoor Gear Hub project about?",
          expected_document=WEB, expected_keywords=["renting"]),
    _case("gen_cv_skills", "generic",
          "What skills does Subham Khadgi mention?",
          expected_document=CV, expected_keywords=["Python"]),
    _case("gen_supervisor", "generic",
          "Who supervised the industrial training?",
          expected_document=INDUSTRIAL, expected_keywords=["Dipshan Pokhrel"]),
    # 5. Follow-up questions
    _case("fol_srs_req", "follow_up", "What are the functional requirements?",
          follow_up="What is in the SRS document by team IRIS?",
          expected_document=SRS, expected_keywords=["functional"]),
    _case("fol_cv_project", "follow_up", "What projects are on the CV?",
          follow_up="Tell me about the cv document.",
          expected_document=CV, expected_keywords=["Weather", "QR Code"]),
    _case("fol_web_obj", "follow_up", "What are the objectives?",
          follow_up="What is the Web Application Project Proposal?",
          expected_document=WEB, expected_keywords=["objective"]),
    _case("fol_indi_learn", "follow_up", "What skills did the trainee develop?",
          follow_up="Summarize the industrial training report IND60308.",
          expected_document=INDUSTRIAL,
          expected_keywords=["team building", "problem-solving"]),
    # 6. Ambiguous (any valid document ranked first is acceptable)
    _case("amb_tech", "ambiguous", "What technologies are used in the project?",
          expected_document=WEB, valid_documents=[WEB, MERGED, CV], ambiguous=True),
    _case("amb_frameworks", "ambiguous", "What frameworks are mentioned?",
          expected_document=CV, valid_documents=[CV, WEB], ambiguous=True),
    _case("amb_databases", "ambiguous", "What databases are used?",
          expected_document=WEB, valid_documents=[WEB, MERGED], ambiguous=True),
    _case("amb_trainee_role", "ambiguous", "What did Subham do?",
          expected_document=CV, valid_documents=[CV, INDUSTRIAL], ambiguous=True),
    # 7. Clearly out-of-topic
    _case("oot_capital", "out_of_topic", "What is the capital of France?",
          expected_document=None, out_of_topic=True),
    _case("oot_book", "out_of_topic", "Who wrote To Kill a Mockingbird?",
          expected_document=None, out_of_topic=True),
    _case("oot_physics", "out_of_topic", "What is Newton's second law of motion?",
          expected_document=None, out_of_topic=True),
    _case("oot_recipe", "out_of_topic", "How do I make a chocolate cake?",
          expected_document=None, out_of_topic=True),
]

__all__ = ["CASES"]
