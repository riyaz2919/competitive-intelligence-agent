from market_gap_agent.config import Settings


def test_fast_mode_reduces_bounded_work_without_disabling_reasoning():
    settings = Settings()

    settings.apply_mode("fast")

    assert settings.max_research_rounds == 1
    assert settings.web_results_per_company == 5
    assert settings.web_results_per_reasoning_action == 3
    assert settings.hackernews_results_per_company == 4
    assert settings.llm_timeout_seconds == 30
    assert settings.llm_max_retries == 0
    assert settings.enable_reasoning_loop is True


def test_standard_mode_preserves_submission_defaults():
    settings = Settings(
        max_research_rounds=2,
        web_results_per_company=12,
        llm_timeout_seconds=45,
    )

    settings.apply_mode("standard")

    assert settings.max_research_rounds == 2
    assert settings.web_results_per_company == 12
    assert settings.llm_timeout_seconds == 45
