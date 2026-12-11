"""Tests for the `postings` reducer -- the dedupe logic the PDF's Step 3
("use tool calling to fetch real postings and remove duplicates") relies on."""

from tests.helpers import make_posting

from talent_scout.state import add_postings


def test_first_call_with_no_existing_postings():
    result = add_postings(None, [make_posting("1")])
    assert [p.id for p in result] == ["1"]


def test_dedupes_by_id():
    existing = [make_posting("1", title="Data Analyst")]
    new = [
        make_posting("1", title="Data Analyst (re-fetched)"),
        make_posting("2", title="Data Scientist", company="Other Co", location="Pune"),
    ]
    result = add_postings(existing, new)
    assert [p.id for p in result] == ["1", "2"]
    # The original posting for id "1" is kept, not overwritten.
    assert result[0].title == "Data Analyst"


def test_dedupes_by_title_company_location_even_with_a_new_id():
    """Catches reposts that come back from the jobs API under a new id."""
    existing = [make_posting("1", title="Data Analyst", company="Acme", location="Bangalore")]
    new = [make_posting("999", title="data analyst", company="ACME", location="bangalore")]
    result = add_postings(existing, new)
    assert len(result) == 1


def test_accumulates_across_multiple_fetch_rounds():
    round_one = add_postings(
        None,
        [make_posting("1", company="A"), make_posting("2", company="B")],
    )
    round_two = add_postings(
        round_one,
        [make_posting("2", company="B"), make_posting("3", company="C")],
    )
    assert [p.id for p in round_two] == ["1", "2", "3"]


def test_empty_new_postings_is_a_no_op():
    existing = [make_posting("1")]
    assert add_postings(existing, []) == existing
    assert add_postings(existing, None) == existing
