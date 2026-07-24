from io import StringIO

from market_gap_agent.progress import configure_progress_logging


def test_progress_logger_has_user_facing_prefix_and_message() -> None:
    stream = StringIO()
    logger = configure_progress_logging(stream)
    added_handlers = [
        handler
        for handler in logger.handlers
        if getattr(handler, "_market_gap_agent_progress", False)
    ]
    try:
        logger.info("Competitor discovery started | target=Example")
        output = stream.getvalue()
        assert "| INFO | [agent] Competitor discovery started | target=Example" in output
    finally:
        for handler in added_handlers:
            logger.removeHandler(handler)
            handler.close()
