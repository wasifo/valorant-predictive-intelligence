"""
Regression tests for stat card rendering in app/stats_ui.py.

Ensures that render_stat_post_card produces proper HTML via st.markdown
with unsafe_allow_html=True, and that no raw HTML tags leak as visible text.
"""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import pandas as pd


class RenderStatPostCardTests(unittest.TestCase):
    """Test render_stat_post_card() output path."""

    def _call_render(self, df: pd.DataFrame, **kwargs):
        """Call render_stat_post_card and capture what st.markdown received."""
        calls = []

        with patch("app.stats_ui.st") as mock_st:
            mock_st.markdown = MagicMock(side_effect=lambda *a, **kw: calls.append((a, kw)))
            # render_empty_state also uses st.markdown
            mock_st.cache_data = MagicMock(return_value=lambda f: f)

            from app.stats_ui import render_stat_post_card
            render_stat_post_card(
                title=kwargs.get("title", "Test Card"),
                rows=df,
                label_col=kwargs.get("label_col", "player"),
                metric_col=kwargs.get("metric_col", "rating"),
                metrics=kwargs.get("metrics", {"rating": {"label": "Rating", "format": ".2f"}}),
                subtitle=kwargs.get("subtitle", ""),
                accent=kwargs.get("accent", "#ff4655"),
                footer=kwargs.get("footer", ""),
            )
        return calls

    def test_renders_via_markdown_with_unsafe_allow_html(self):
        """Card must be rendered through st.markdown with unsafe_allow_html=True."""
        df = pd.DataFrame({
            "player": ["aspas", "Leo"],
            "team": ["LEV", "LEV"],
            "rating": [1.42, 1.31],
        })
        calls = self._call_render(df)
        self.assertGreaterEqual(len(calls), 1, "Expected at least one st.markdown call")

        # At least one call must have unsafe_allow_html=True
        html_calls = [c for c in calls if c[1].get("unsafe_allow_html") is True]
        self.assertGreaterEqual(len(html_calls), 1,
                                "Expected st.markdown to be called with unsafe_allow_html=True")

    def test_no_raw_html_as_visible_text(self):
        """The rendered HTML string should not contain patterns that Streamlit
        would show as visible text (i.e. HTML tags must be in properly rendered
        HTML, not escaped or orphaned)."""
        df = pd.DataFrame({
            "player": ["aspas", "Leo", "tuyz"],
            "team": ["LEV", "LEV", "LEV"],
            "rating": [1.42, 1.31, 1.28],
        })
        calls = self._call_render(df)
        html_calls = [c for c in calls if c[1].get("unsafe_allow_html") is True]
        self.assertGreaterEqual(len(html_calls), 1)

        card_html = html_calls[0][0][0]

        # The HTML string itself contains <div and <span (that's expected),
        # but it must NOT contain &lt;div or &lt;span (escaped tags = visible text)
        self.assertNotIn("&lt;div", card_html, "Found escaped <div> tag — would render as visible HTML text")
        self.assertNotIn("&lt;span", card_html, "Found escaped <span> tag — would render as visible HTML text")

        # Verify the complete HTML is a single contiguous block — no blank lines
        # between tags (which cause CommonMark to break rendering)
        lines = card_html.strip().split("\n")
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped == "" and i > 0 and i < len(lines) - 1:
                # Check if blank line is between two HTML tag lines
                prev_has_tag = "<" in lines[i - 1]
                next_has_tag = "<" in lines[i + 1] if i + 1 < len(lines) else False
                if prev_has_tag and next_has_tag:
                    self.fail(
                        f"Blank line found between HTML tags at line {i} — "
                        f"this causes CommonMark to break HTML rendering"
                    )

    def test_empty_dataframe_renders_empty_state(self):
        """Empty DataFrame should render a graceful empty state, not crash."""
        df = pd.DataFrame(columns=["player", "team", "rating"])
        calls = self._call_render(df)
        # Should have rendered something (the empty state message)
        self.assertGreaterEqual(len(calls), 1)

    def test_card_contains_player_names_and_values(self):
        """Rendered card should contain the actual data from the DataFrame."""
        df = pd.DataFrame({
            "player": ["aspas", "Leo"],
            "team": ["LEV", "LEV"],
            "rating": [1.42, 1.31],
        })
        calls = self._call_render(df)
        html_calls = [c for c in calls if c[1].get("unsafe_allow_html") is True]
        card_html = html_calls[0][0][0]

        self.assertIn("aspas", card_html)
        self.assertIn("Leo", card_html)
        self.assertIn("Test Card", card_html)

    def test_footer_and_subtitle_included_when_provided(self):
        """Footer and subtitle should appear in the rendered HTML."""
        df = pd.DataFrame({
            "player": ["aspas"],
            "team": ["LEV"],
            "rating": [1.42],
        })
        calls = self._call_render(df, subtitle="Test subtitle", footer="Test footer")
        html_calls = [c for c in calls if c[1].get("unsafe_allow_html") is True]
        card_html = html_calls[0][0][0]

        self.assertIn("Test subtitle", card_html)
        self.assertIn("Test footer", card_html)

    def test_card_with_missing_columns_does_not_crash(self):
        """Card should handle DataFrames missing optional columns like 'team'."""
        df = pd.DataFrame({
            "player": ["aspas", "Leo"],
            "rating": [1.42, 1.31],
        })
        # Should not raise
        calls = self._call_render(df)
        self.assertGreaterEqual(len(calls), 1)


class CardFunctionContractTests(unittest.TestCase):
    """Test that the card() helper in styles.py always calls st.markdown
    with unsafe_allow_html=True."""

    def test_card_calls_markdown_with_unsafe_allow(self):
        with patch("app.styles.st") as mock_st:
            mock_st.markdown = MagicMock()
            from app.styles import card
            card("<div>test</div>", accent="#ff4655")
            mock_st.markdown.assert_called_once()
            _, kwargs = mock_st.markdown.call_args
            self.assertTrue(kwargs.get("unsafe_allow_html"),
                            "card() must pass unsafe_allow_html=True")


if __name__ == "__main__":
    unittest.main()
