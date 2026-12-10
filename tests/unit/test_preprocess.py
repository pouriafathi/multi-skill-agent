"""Unit tests for the preprocessing node."""

from skill_agent.nodes.preprocess import preprocess, preprocess_node


def test_persian_prompt_is_normalized_and_described():
    result = preprocess("لطفا اين متن را خلاصه كن")  # Arabic yeh and kaf

    assert result.normalized == "لطفا این متن را خلاصه کن"
    assert result.language == "fa"
    assert result.request_language == "fa"
    assert any("Persian yeh" in step for step in result.normalization_steps)
    assert result.word_count == 6
    assert not result.looks_numeric


def test_numeric_signals_cover_persian_digits():
    result = preprocess("۲۵ درصد از ۳۸۰ هزار تومان چقدر میشه؟")

    assert result.has_digits and result.has_number_words and result.looks_numeric


def test_mixed_prompt_keeps_original_and_guesses_request_language():
    text = "Translate into English: امروز هوا آفتابی است"

    result = preprocess(text)

    assert result.original == text
    assert result.language == "mixed"
    assert result.request_language == "en"
    assert 0 < result.persian_ratio < 1


def test_node_returns_state_update():
    update = preprocess_node({"user_input": "Hello there"})

    assert update["preprocessed"].language == "en"
