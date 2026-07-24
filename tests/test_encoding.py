from market_gap_agent.encoding import repair_mojibake


def test_repairs_common_utf8_windows_1252_mojibake():
    assert repair_mojibake("Linearâ€™s workflow â€” fast") == "Linear’s workflow — fast"


def test_leaves_valid_unicode_unchanged():
    assert repair_mojibake("Linear’s workflow — fast") == "Linear’s workflow — fast"
