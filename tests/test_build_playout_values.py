"""Tests for scripts/build_playout_values.py: the seatings of each opponent field."""

from build_playout_values import FOUR_PLAYERS, HEURISTIC, STYLES, deal_games


def net_agent(observation, actions, rng):
    """Stands in for the dev net; only its identity matters here."""
    return actions[0]


def heuristic_style(observation, actions, rng):
    return actions[0]


def greedy_style(observation, actions, rng):
    return actions[0]


def net_style(observation, actions, rng):
    return actions[0]


STYLE_AGENTS = [heuristic_style, greedy_style, net_style]
# Enough deals for every shift to meet every net seat.
DEALS_CHECKED = 3


def test_styles_field_seats_net_once_and_each_style_once():
    """
    catches: the net in more than one seat (or not in its listed seat), a style missing or doubled
    at a table, the shift not moving with the deal (a style stuck behind the net), and an rng label
    that names a different game than evaluate.mixed_table_differences.
    """
    # Over 3 deals, count which style sits right after the net.
    after_net_counts = {}
    for style in STYLE_AGENTS:
        after_net_counts[style] = 0

    for deal_index in range(DEALS_CHECKED):
        games = deal_games(STYLES, deal_index, net_agent, STYLE_AGENTS)
        assert len(games) == FOUR_PLAYERS
        for net_seat in range(FOUR_PLAYERS):
            rng_label, seat_agents, net_seats = games[net_seat]
            assert net_seats == (net_seat,)
            assert seat_agents.count(net_agent) == 1
            assert seat_agents[net_seat] is net_agent
            for style in STYLE_AGENTS:
                assert seat_agents.count(style) == 1
            shift = (deal_index + net_seat) % len(STYLE_AGENTS)
            assert rng_label == f"{net_seat}:mixed{shift}"
            after_net_counts[seat_agents[(net_seat + 1) % FOUR_PLAYERS]] += 1

    # 12 games: each style sits right after the net 4 times.
    for style in STYLE_AGENTS:
        assert after_net_counts[style] == DEALS_CHECKED * FOUR_PLAYERS // len(STYLE_AGENTS)


def test_heuristic_field_unchanged():
    """catches: the refactor changing the heuristic field (rotation labels, the net's seat)."""
    games = deal_games(HEURISTIC, 0, net_agent, [])
    for rotation in range(FOUR_PLAYERS):
        rng_label, seat_agents, net_seats = games[rotation]
        assert rng_label == rotation
        assert net_seats == (rotation,)
        assert seat_agents.count(net_agent) == 1
