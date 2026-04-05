# WILLMINDER Stat Audit

## Discovery Summary

The current discovery catalog is stored in:

- `data/willminder_post_catalog.json`
- `data/willminder_post_catalog.csv`

Discovery was built from indexed/public references to willminder stat posts because direct X/Twitter scraping is unreliable and frequently blocked. The catalog currently confirms the following recurring post formats:

1. Player rating leaderboards by event or regular season scope
2. Clutch% leaderboards with qualifier rules
3. First-blood / entry spotlight cards
4. Team pistol-round win rate leaderboards
5. Team retake success rate leaderboards
6. Weapon-specific novelty leaderboards such as Classic kills
7. Event-day top performer recap cards

## Implemented Formats

These are fully database-backed and live in the app today:

- Top rated players
- Top ACS / ADR / K/D / KAST / HS% players
- First blood count and first blood success rate
- Player event splits
- Player stage-bucket splits
- Player map splits
- Event-day top performers
- Team match win%, map win%, attack-side win%, defense-side win%, pistol win%, overtime win%
- Team map pool strength
- Team reliance metrics using top-player kill share and top-player first-kill share
- Best players per map
- Best teams per map
- Common team compositions by map
- Player profile cards and trend views
- Team profile cards and contribution views

## Partially Supported Formats

These have meaningful live coverage, but not the full willminder-style granularity:

- Player impact metrics
  - Live today through rating, ACS, ADR, entry success, and kill share
  - No proprietary impact score is computed yet
- Event/day performance
  - Event and day splits are live
  - Multi-day event narrative cards still need more curated templates
- Team reliance analysis
  - Kill-share and entry-share dependence are live
  - Round-win impact dependence is not yet available
- Side-specific performance
  - Team attack / defense / pistol / overtime splits are live
  - Player attack-vs-defense splits are not source-backed yet

## Unsupported Formats

These are not currently possible from the cached VLR match-detail pipeline:

- Clutch%
- 1v1 / 1v2 / 1v3 clutch splits
- Eco / anti-eco conversion
- Post-plant conversion
- Retake success rate
- Attack-side first bloods by player
- Defense-side first bloods by player
- Round-win kill share
- Weapon-specific kill leaderboards such as Classic kills
- Ability-event stats such as ult kills

## Why Unsupported

The current DB stores:

- match metadata
- map results
- player per-map lines
- round winners / side winners

It does **not** store:

- per-round player events
- clutch attempts / outcomes
- site-plant state
- economy state
- weapon kill attribution
- OCR-extracted leaderboard images from tweet media

## Formats Requiring OCR From Tweet Images

The following format families may require OCR or an alternate source if X embeds are the only public evidence:

- Image-only top-10 stat cards without quoted article text
- Weapon-specific novelty leaderboards
- Certain event-day recaps where article snippets do not expose the full ranking
- Some qualifier-rule annotations shown only inside the tweet image

## Next Data Upgrade

The next unlock is a richer event pipeline with per-round player events. That would enable:

- clutch%
- eco / anti-eco
- post-plant and retake
- side-specific entry stats
- weapon-level kill analytics
- more exact willminder post replication
