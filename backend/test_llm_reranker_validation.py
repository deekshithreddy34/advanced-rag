from app.llm.client import LLMError

from app.retrieval.llm_reranker import LLMReranker


valid_ids = {"C1", "C2", "C3"}


test_cases = [
    (
        '{"ranking": ["C3", "C1", "C2"]}',
        True
    ),
    (
        '{"ranking": ["C1", "C1", "C2"]}',
        False
    ),
    (
        '{"ranking": ["C1", "C2", "C9"]}',
        False
    ),
    (
        '{"ranking": ["C1"]}',
        False
    ),
    (
        'Invalid JSON response',
        False
    ),
    (
        '```json\n{"ranking": ["C1", "C2", "C3"]}\n```',
        True
    )
]


for index, (response, expected) in enumerate(
    test_cases,
    start=1
):

    try:

        ranking = LLMReranker.parse_ranking(
            response=response,
            valid_ids=valid_ids
        )

        actual = True

    except LLMError:

        actual = False

    assert actual == expected, (
        f"Test {index} failed"
    )

    print(f"Test {index}: PASSED")


print("\nAll validation tests passed.")