from dataclasses import asdict

from revdict.http_api import ResultResponse


def test_result_response_exposes_the_matched_sense_explanation():
    response = ResultResponse.from_search_item(
        {
            "headword": "girl",
            "pos": "noun",
            "definition": "a female human offspring",
            "examples": [],
            "synonyms": None,
            "relevance": 88,
            "label": "neutral",
            "polarity": "neutral",
            "matched_definition": "A machine or vehicle",
            "matched_pos": "noun",
        },
        headword="girl",
        relevance=88,
    )

    payload = asdict(response)
    assert payload["definition"] == "a female human offspring"
    assert payload["matched_definition"] == "A machine or vehicle"
    assert payload["matched_sense"] == "Matched sense: A machine or vehicle"
