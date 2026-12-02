import pytest

from tos_pipeline import PipelineConfig, process_text

SAMPLE = """Acme Terms of Service
Last updated: March 3, 2025

1. Acceptance
By using Acme you agree to these Terms.

2. Accounts
You must be at least 13 years old to use the Services. You are responsible for your password.
You must not:
\u2022 share your password with anyone;
\u2022 create accounts by automated means; or
\u2022 impersonate another person.

3. Fees and Payment
Subscriptions renew automatically unless you cancel. Fees are non-refundable except where required by law.

4. Disclaimer of warranties
THE SERVICES ARE PROVIDED AS IS WITHOUT WARRANTY OF ANY KIND.

5. Governing law
These Terms are governed by the laws of California."""


def invariants(r):
    text, prev_end = r["document_text"], -1
    for c in r["clauses"]:
        assert text[c["char_start"]:c["char_end"]] == c["text"]       # exact substring -> highlightable
        assert c["char_start"] >= prev_end                              # ordered, non-overlapping
        prev_end = c["char_end"]


GROUP = PipelineConfig(list_mode="group")


def test_generic_tos_is_split_per_section_with_headings():
    r = process_text(SAMPLE, config=GROUP)
    invariants(r)
    heads = [c["section_heading"] for c in r["clauses"]]
    assert heads == ["1. Acceptance", "2. Accounts", "3. Fees and Payment", "4. Disclaimer of warranties", "5. Governing law"]
    assert r["document"]["dates"] == {"last_updated": "March 3, 2025"}


def test_lead_in_stays_with_its_bullets():
    r = process_text(SAMPLE, config=GROUP)
    c = r["clauses"][1]
    assert "You must not:" in c["text"] and c["text"].count("\u2022") == 3 and c["list_item_count"] == 3


def test_raw_offsets_point_into_the_users_original_text():
    r = process_text(SAMPLE)
    for c in r["clauses"]:
        raw = SAMPLE[c["raw_char_start"]:c["raw_char_end"]]
        assert c["text"].split()[0] in raw and c["text"].split()[-1].strip("\u2022;") in raw


def test_long_paragraph_is_split_on_sentences_and_stays_contiguous():
    sentence = "The provider may change these terms at any time without notice to you. "
    r = process_text("1. Changes\n\n" + sentence * 60, config=PipelineConfig(max_clause_chars=900, target_chunk_chars=600))
    invariants(r)
    assert len(r["clauses"]) > 3
    assert all(c["char_count"] <= 900 for c in r["clauses"])
    assert all(c["text"].rstrip().endswith(".") for c in r["clauses"])
    assert r["clauses"][1]["notes"].count("split_from_long_text") == 1


def test_abbreviations_do_not_split_sentences():
    text = "1. Parties\n\n" + ("Acme Inc. and Beta Ltd. agree that U.S. law applies, e.g. in Section 5.2. " * 30)
    r = process_text(text, config=PipelineConfig(max_clause_chars=500, target_chunk_chars=300))
    assert not any(c["text"].rstrip().endswith(("Inc.", "Ltd.", "U.S.")) for c in r["clauses"])


def test_hard_wrapped_text_without_blank_lines():
    wrapped = ("You may not use the services in any way that is unlawful or harmful to other people or to\n"
               "the company. We may suspend your account if you break these rules or if we are required to\n"
               "do so by law.\n"
               "Fees are charged monthly in advance and are not refundable except where the law requires it,\n"
               "in which case we will refund the unused part of the period you have already paid for.\n"
               "These terms are governed by the laws of California and disputes go to the courts there.")
    r = process_text(wrapped)
    invariants(r)
    assert len(r["clauses"]) == 3


def test_form_feed_marks_pages_and_paragraph_continues_across_them():
    page1 = "1. Use\n\nWe may suspend your account if you materially breach these terms or if we are legally required to do so, and"
    page2 = "we will tell you why unless the law prevents us from doing so.\n\n2. Fees\n\nFees are charged monthly."
    r = process_text(page1 + "\f" + page2)
    first = r["clauses"][0]
    assert (first["page_number"], first["end_page"]) == (1, 2) and "and we will tell you" in first["text"]


def test_empty_text_is_rejected():
    with pytest.raises(ValueError):
        process_text("   \n  ")


def test_page_counters_and_timestamps_in_pasted_text_are_dropped():
    text = "1. Use\n\nYou may use the service.\n\n10/30/26, 12:18 AM Terms of Service\nhttps://x.com/terms 3/10\n\n2. Fees\n\nFees apply."
    r = process_text(text)
    assert "12:18" not in r["document_text"] and "3/10" not in r["document_text"]


def test_split_mode_bullets_are_separate_clauses_with_lead_in():
    r = process_text(SAMPLE, config=PipelineConfig(list_mode="split"))
    invariants(r)
    items = [c for c in r["clauses"] if c["lead_in"]]
    assert len(items) == 3 and all(c["lead_in"].endswith("You must not:") for c in items)
    assert not any("ends_mid_sentence" in c["review_reasons"] for c in items)   # bullets need no full stop


def test_toc_noise_and_page_break_fragments():
    text = ("Example Terms of Service\n\nTable of Contents\n\nAbout Our Services\n\nPrivacy And Data\n\n"
            "Dispute Resolution\n\n> 4 [ox ~ > [ox O > > oO\n\n"
            "About Our Services\n\nWe provide messaging. There are important differences\n\n"
            "between our Services and a telephone. You must use other ways to call emergency services.\n\n"
            "Back to top\n\nDispute Resolution\n\nYou agree to resolve disputes in the courts of California.")
    r = process_text(text, config=PipelineConfig(list_mode="split"))
    invariants(r)
    texts = [c["text"] for c in r["clauses"]]
    assert not any("Table of Contents" in t or "[ox" in t or "Back to top" in t for t in texts)
    merged = next(t for t in texts if "important differences" in t)
    assert "between our Services" in merged                                    # sentence re-joined
    assert [c["section_heading"] for c in r["clauses"]] == ["About Our Services", "Dispute Resolution"]


def test_publisher_summary_boxes_are_not_clauses():
    text = ("1. Accounts\n\nYou must keep your password secure. We may suspend your account at any time.\n\n"
            "In short: Keep your account secure. We may suspend it.\n\n"
            "2. Fees\n\nFees are non-refundable.")
    r = process_text(text)
    assert not any(c["text"].lower().startswith("in short") for c in r["clauses"])
    assert any(o["segment_type"] == "plain_summary" for o in r["other_segments"])
