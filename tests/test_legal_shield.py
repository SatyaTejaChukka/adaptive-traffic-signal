"""Exhaustive state-machine and legal-phase shield invariant tests (Phase C2)."""

from collections import deque
from dataclasses import replace

import pytest

from config import APPROACH_ORDER, GREEN_MODE_SPECS
from headless_runner import HeadlessTrafficEnv
from seepagerl import (
    ApproachConflictConfig,
    HeadlessEnvContractAdapter,
    LegalPhaseShield,
    RequestedAction,
    SignalAutomaton,
    SignalTimingConfig,
)


def _explore_automaton_reachable_states(timing: SignalTimingConfig, max_states: int = 2000) -> int:
    """Exhaustively traverses reachable automaton states and verifies hardware invariants."""
    shield = LegalPhaseShield(timing=timing)
    conflicts = {frozenset((a, b)) for a, b in shield.conflicts.conflict_pairs}

    def _sig_key(automaton: SignalAutomaton):
        return (automaton.state, automaton._pending_target, automaton._pending_green_budget, automaton._pending_min_green)

    visited = set()
    root = SignalAutomaton(timing=timing)
    queue = deque([root])
    visited.add(_sig_key(root))

    while queue and len(visited) < max_states:
        curr = queue.popleft()
        s = curr.state

        active_auto = curr.active_approaches
        active_shield = shield.active_approaches(s)
        assert active_auto == active_shield
        assert len(active_auto) <= 1
        for i in range(len(active_auto)):
            for j in range(i + 1, len(active_auto)):
                assert frozenset((active_auto[i], active_auto[j])) not in conflicts

        # Automaton and independent shield must agree identically on legal boundary actions.
        assert curr.legal_action_indices() == shield.legal_action_indices(s)
        if s.color != "GREEN" or s.green_rem_sec > 0 or s.green_elapsed_sec < s.green_min_sec:
            assert curr.legal_action_indices() == ()
            assert active_auto == () or s.color == "GREEN"
            assert not curr.gap_out() if (s.color != "GREEN" or s.green_rem_sec <= 0 or s.green_elapsed_sec < s.green_min_sec) else True

        # Check all 12 action requests at this state.
        for a_idx in range(12):
            branch = SignalAutomaton(timing=timing)
            branch._state = curr.state
            branch._pending_target = curr._pending_target
            branch._pending_green_budget = curr._pending_green_budget
            branch._pending_min_green = curr._pending_min_green

            decision = shield.check_request(a_idx, s)
            if decision.allowed:
                before_phase = s.phase_idx
                next_state = branch.request(a_idx)
                assert decision.executed_action_idx == a_idx
                if a_idx // 3 != before_phase:
                    expected_clear = timing.yellow_duration_sec > 0 or timing.all_red_duration_sec > 0
                    assert decision.requires_clearance is expected_clear
                    if timing.yellow_duration_sec > 0:
                        assert next_state.color == "YELLOW"
                        assert next_state.yellow_rem_sec == timing.yellow_duration_sec
                    elif timing.all_red_duration_sec > 0:
                        assert next_state.color == "ALL_RED"
                        assert next_state.all_red_rem_sec == timing.all_red_duration_sec
                    else:
                        assert next_state.color == "GREEN"
                        assert next_state.phase_idx == a_idx // 3
                else:
                    assert decision.requires_clearance is False
                    assert next_state.color == "GREEN"
                    assert next_state.phase_idx == before_phase
                assert next_state.green_rem_sec <= next_state.max_green_sec
                k = _sig_key(branch)
                if k not in visited:
                    visited.add(k)
                    queue.append(branch)
            else:
                with pytest.raises(ValueError):
                    branch.request(a_idx)

        # Advance 1 tick cleanly if interval is active.
        if s.color != "GREEN" or s.green_rem_sec > 0:
            nxt = SignalAutomaton(timing=timing)
            nxt._state = curr.state
            nxt._pending_target = curr._pending_target
            nxt._pending_green_budget = curr._pending_green_budget
            nxt._pending_min_green = curr._pending_min_green
            nxt.tick()
            assert nxt.state.green_elapsed_sec <= nxt.state.max_green_sec
            k = _sig_key(nxt)
            if k not in visited:
                visited.add(k)
                queue.append(nxt)

        # Also test legal gap_out transition when green_elapsed >= green_min.
        if s.color == "GREEN" and s.green_rem_sec > 0 and s.green_elapsed_sec >= s.green_min_sec:
            gap = SignalAutomaton(timing=timing)
            gap._state = curr.state
            gap._pending_target = curr._pending_target
            gap._pending_green_budget = curr._pending_green_budget
            gap._pending_min_green = curr._pending_min_green
            assert gap.gap_out() is True
            assert gap.state.green_rem_sec == 0
            k = _sig_key(gap)
            if k not in visited:
                visited.add(k)
                queue.append(gap)

    return len(visited)


@pytest.mark.parametrize(
    "yellow,all_red",
    [(3, 2), (1, 1), (0, 2), (2, 0), (0, 0)],
)
def test_exhaustive_signal_automaton_and_shield_reachability(yellow: int, all_red: int):
    timing = replace(
        SignalTimingConfig(),
        yellow_duration_sec=yellow,
        all_red_duration_sec=all_red,
    )
    visited = _explore_automaton_reachable_states(timing)
    assert visited >= 40


def test_legal_shield_rejects_bad_configs_and_fails_closed():
    bad_conflicts = ApproachConflictConfig(
        phase_active_map=(("North",), ("East",), ("South",), ("West",)),
        conflict_pairs=(("North", "South"),),
    )
    assert LegalPhaseShield(conflicts=bad_conflicts).active_approaches(
        SignalAutomaton().state
    ) == ("North",)

    with pytest.raises(ValueError, match="violates mode bounds"):
        LegalPhaseShield(action_space={0: ("North", 0, 99)})

    shield = LegalPhaseShield()
    auto = SignalAutomaton()
    dec = shield.check_request(99, auto.state)
    assert dec.allowed is False
    assert dec.executed_action_idx == -1
    assert "unknown_action" in dec.blocked_reason

    auto.request(3)  # Enter YELLOW clearance
    mid_dec = shield.check_request(0, auto.state)
    assert mid_dec.allowed is False
    assert "clearance_active" in mid_dec.blocked_reason
    assert all(v == float("-inf") for v in shield.legal_mask(auto.state))

    # Override out of mode bounds [4, 11] for mode 1
    boundary = SignalAutomaton().state
    bad_ovr = shield.check_request(4, boundary, green_budget_override=12)
    assert bad_ovr.allowed is False
    assert "budget_above_max" in bad_ovr.blocked_reason


def test_contract_adapter_fails_closed_via_legal_shield_without_mutating_env():
    env = HeadlessTrafficEnv(sim_duration_sec=60.0, seed=7)
    adapter = HeadlessEnvContractAdapter(env)

    # First enter mid-green live interval (5 ticks remaining) so new request is illegal
    env.begin_macro_action(0)
    obs_mid = adapter.observe()
    illegal_req = RequestedAction(
        action_idx=3,
        target_approach="East",
        phase_idx=1,
        max_green_sec=6,
        active_weights=(0.3, 0.5, 0.2),
    )
    with pytest.raises(ValueError, match="LegalPhaseShield blocked"):
        adapter.step_contract(illegal_req)
    assert adapter.observe() == obs_mid
    assert env.decisions_count == 1
    assert env.current_time == 0.0


def test_legal_shield_is_independent_of_edf_wait_or_queues():
    shield = LegalPhaseShield()
    auto = SignalAutomaton()
    mask = shield.legal_mask(auto.state)
    # Legal shield permits every phase/mode at a decision boundary regardless of traffic or waits.
    assert len(mask) == 12
    assert all(v == 0.0 for v in mask)
    assert all(isinstance(spec, tuple) and len(spec) == 4 for spec in GREEN_MODE_SPECS)
    assert len(APPROACH_ORDER) == 4
