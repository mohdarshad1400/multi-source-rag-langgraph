from rag_pipeline.agents.verification import ClaimCheck, VerificationAgent, VerificationOutput
from tests.agents.mocks import SequenceLLM, document

DOCS = [document("p1", "Employees get 24 days of paid leave per year.")]


def state(**overrides):
    base = {
        "question": "How many leave days do I get?",
        "documents": DOCS,
        "answer": "You get 24 days [1].",
        "answerable": True,
    }
    return {**base, **overrides}


def claims(*supported: bool) -> VerificationOutput:
    return VerificationOutput(
        claims=[ClaimCheck(claim=f"claim {i}", supported=s) for i, s in enumerate(supported)]
    )


def test_all_claims_supported_is_grounded():
    result = VerificationAgent(SequenceLLM(claims(True, True)))(state())
    assert result["confidence"] == 1.0
    assert result["grounded"] is True
    assert result["feedback"] == ""


def test_confidence_is_share_of_supported_claims():
    result = VerificationAgent(SequenceLLM(claims(True, True, True, False)))(state())
    assert result["confidence"] == 0.75
    assert result["grounded"] is True
    assert result["unsupported_claims"] == ["claim 3"]


def test_below_threshold_is_not_grounded_and_gives_feedback():
    output = VerificationOutput(
        claims=[
            ClaimCheck(claim="You get 24 days", supported=True, source=1),
            ClaimCheck(claim="Leave resets in April", supported=False),
        ],
        missing_info="When the leave year starts",
    )
    result = VerificationAgent(SequenceLLM(output), min_confidence=0.7)(state())

    assert result["confidence"] == 0.5
    assert result["grounded"] is False
    assert "Leave resets in April" in result["feedback"]
    assert "When the leave year starts" in result["feedback"]


def test_unanswerable_skips_llm_and_is_not_grounded():
    llm = SequenceLLM()
    result = VerificationAgent(llm)(state(answerable=False, answer="Sources do not say."))
    assert result["grounded"] is False
    assert result["confidence"] == 0.0
    assert "Sources do not say." in result["feedback"]
    assert llm.calls == []


def test_no_claims_is_not_grounded():
    result = VerificationAgent(SequenceLLM(VerificationOutput(claims=[])))(state())
    assert result["grounded"] is False


def test_llm_failure_fails_closed():
    result = VerificationAgent(SequenceLLM(TimeoutError("azure timeout")))(state())
    assert result["grounded"] is False
    assert result["verification_error"] is True


def test_prompt_contains_sources_question_and_answer():
    llm = SequenceLLM(claims(True))
    VerificationAgent(llm)(state())
    assert "24 days of paid leave" in llm.last_system_prompt
    assert "How many leave days do I get?" in llm.last_user_message
    assert "You get 24 days [1]." in llm.last_user_message
