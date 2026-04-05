import unittest
from unittest.mock import patch

from src.scraper import VLRScraper


MATCH_STATS_HTML = """
<html>
  <body>
    <div class="match-header">
      <a class="match-header-event" href="/event/2999/vct-2026-americas-stage-1/group-stage">
        <div>
          <div>VCT 2026: Americas Stage 1</div>
          <div class="match-header-event-series">Group Stage: Week 5</div>
        </div>
      </a>
      <div class="match-header-link-name"><span class="wf-title-med">Sentinels</span></div>
      <div class="match-header-link-name"><span class="wf-title-med">NRG</span></div>
      <div class="match-header-vs-score"><span class="js-spoiler">2:1</span></div>
      <div class="moment-tz-convert" data-utc-ts="2026-05-10 20:00:00"></div>
    </div>

    <div class="vm-stats-game" data-game-id="all"></div>

    <div class="vm-stats-game" data-game-id="163149">
      <div class="map">
        <div>
          <span>
            Sunset
            <span class="picked mod-2 ge-text-light">PICK</span>
          </span>
        </div>
      </div>
      <div class="score">13</div>
      <div class="score">11</div>

      <table class="wf-table-inset mod-overview">
        <tbody>
          <tr>
            <td class="mod-player">
              <div>
                <i class="flag mod-id" title="Indonesia"></i>
                <a href="/player/1743/blazek1ng">
                  <div class="text-of">blaZek1ng</div>
                  <div>GE</div>
                </a>
              </div>
            </td>
            <td class="mod-agents"><img alt="sova" title="Sova" src="/img/vlr/game/agents/sova.png"/></td>
            <td class="mod-stat"><span class="side mod-side mod-both">1.21</span><span class="side mod-side mod-t">1.30</span></td>
            <td class="mod-stat"><span class="side mod-side mod-both">245</span><span class="side mod-side mod-t">250</span></td>
            <td class="mod-stat"><span class="side mod-side mod-both">18</span><span class="side mod-side mod-t">11</span></td>
            <td class="mod-stat"><span class="side mod-both">15</span><span class="side mod-t">8</span></td>
            <td class="mod-stat"><span class="side mod-both">7</span><span class="side mod-t">4</span></td>
            <td class="mod-stat"><span class="side mod-both">3</span><span class="side mod-t">3</span></td>
            <td class="mod-stat"><span class="side mod-both">74%</span><span class="side mod-t">80%</span></td>
            <td class="mod-stat"><span class="side mod-both">161</span><span class="side mod-t">170</span></td>
            <td class="mod-stat"><span class="side mod-both">29%</span><span class="side mod-t">31%</span></td>
            <td class="mod-stat"><span class="side mod-both">3</span><span class="side mod-t">2</span></td>
            <td class="mod-stat"><span class="side mod-both">1</span><span class="side mod-t">1</span></td>
            <td class="mod-stat"><span class="side mod-both">2</span><span class="side mod-t">1</span></td>
          </tr>
        </tbody>
      </table>

      <table class="wf-table-inset mod-overview">
        <tbody>
          <tr>
            <td class="mod-player">
              <div>
                <a href="/player/8000/victor">
                  <div class="text-of">Victor</div>
                  <div>NRG</div>
                </a>
              </div>
            </td>
            <td class="mod-agents"><img alt="raze" title="Raze" src="/img/vlr/game/agents/raze.png"/></td>
            <td class="mod-stat"><span class="side mod-side mod-both">0.98</span></td>
            <td class="mod-stat"><span class="side mod-side mod-both">220</span></td>
            <td class="mod-stat"><span class="side mod-side mod-both">16</span></td>
            <td class="mod-stat"><span class="side mod-both">17</span></td>
            <td class="mod-stat"><span class="side mod-both">5</span></td>
            <td class="mod-stat"><span class="side mod-both">-1</span></td>
            <td class="mod-stat"><span class="side mod-both">69%</span></td>
            <td class="mod-stat"><span class="side mod-both">143</span></td>
            <td class="mod-stat"><span class="side mod-both">21%</span></td>
            <td class="mod-stat"><span class="side mod-both">2</span></td>
            <td class="mod-stat"><span class="side mod-both">2</span></td>
            <td class="mod-stat"><span class="side mod-both">0</span></td>
          </tr>
        </tbody>
      </table>

      <div class="vlr-rounds-row">
        <div class="vlr-rounds-row-col">
          <div class="team">SEN</div>
          <div class="team">NRG</div>
        </div>
        <div class="vlr-rounds-row-col" title="1-0">
          <div class="rnd-num">1</div>
          <div class="rnd-sq mod-win mod-t"><img src="/img/vlr/game/round/elim.webp"/></div>
          <div class="rnd-sq"></div>
        </div>
        <div class="vlr-rounds-row-col" title="1-1">
          <div class="rnd-num">2</div>
          <div class="rnd-sq"></div>
          <div class="rnd-sq mod-win mod-ct"><img src="/img/vlr/game/round/defuse.webp"/></div>
        </div>
      </div>
    </div>
  </body>
</html>
"""


class MatchStatsDetailParserTests(unittest.TestCase):
    def test_match_detail_parser_extracts_clean_map_stats_and_round_history(self):
        def fake_fetch(self, url, bust_cache=False):
            return MATCH_STATS_HTML

        scraper = VLRScraper(use_cache=False)
        with patch.object(VLRScraper, "_fetch", autospec=True, side_effect=fake_fetch):
            detail = scraper.get_match_detail(
                "645503",
                url="https://www.vlr.gg/645503/sentinels-vs-nrg-vct-2026-americas-stage-1-w5",
            )

        self.assertIsNotNone(detail)
        self.assertEqual(detail["maps"][0]["map_name"], "Sunset")
        self.assertEqual(detail["maps"][0]["score_a"], 13)
        self.assertEqual(detail["maps"][0]["score_b"], 11)

        self.assertEqual(len(detail["player_stats"]), 2)
        first_player = detail["player_stats"][0]
        self.assertEqual(first_player["player"], "blaZek1ng")
        self.assertEqual(first_player["country"], "Indonesia")
        self.assertEqual(first_player["team_label"], "Sentinels")
        self.assertEqual(first_player["agent"], "Sova")
        self.assertEqual(first_player["map_name"], "Sunset")
        self.assertEqual(first_player["rating"], 1.21)
        self.assertEqual(first_player["acs"], 245.0)
        self.assertEqual(first_player["kills"], 18)
        self.assertEqual(first_player["deaths"], 15)
        self.assertEqual(first_player["assists"], 7)
        self.assertEqual(first_player["plus_minus"], 3)
        self.assertEqual(first_player["kast"], 74.0)
        self.assertEqual(first_player["adr"], 161.0)
        self.assertEqual(first_player["headshot_pct"], 29.0)
        self.assertEqual(first_player["fk"], 3)
        self.assertEqual(first_player["fd"], 1)

        self.assertEqual(len(detail["map_rounds"]), 2)
        self.assertEqual(detail["map_rounds"][0]["winning_team_side"], "a")
        self.assertEqual(detail["map_rounds"][0]["winning_side"], "T")
        self.assertEqual(detail["map_rounds"][0]["win_type"], "elim")
        self.assertEqual(detail["map_rounds"][0]["score_a_after"], 1)
        self.assertEqual(detail["map_rounds"][0]["score_b_after"], 0)
        self.assertEqual(detail["map_rounds"][1]["winning_team_side"], "b")
        self.assertEqual(detail["map_rounds"][1]["winning_side"], "CT")
        self.assertEqual(detail["map_rounds"][1]["win_type"], "defuse")


if __name__ == "__main__":
    unittest.main()
