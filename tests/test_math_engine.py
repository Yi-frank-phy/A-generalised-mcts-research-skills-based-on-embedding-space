import math
import pytest

from dte_backend.math_engine import (
    allocate_frontier,
    allocate_one_action_frontier,
    boltzmann_allocation,
    boltzmann_probabilities,
    calculate_ucb,
    derive_selection_quantile,
    discretize_allocation,
    select_next_index,
)
from dte_backend.models import SearchNode


def test_ucb_is_exact_value_plus_sd_and_ignores_temperature_controls():
    assert calculate_ucb(score=0.6, uncertainty=0.25) == 0.85
    assert calculate_ucb(score=0.6, uncertainty=0.25, tau=0.0, c_explore=0.0) == 0.85
    assert calculate_ucb(score=0.6, uncertainty=0.25, tau=99.0, c_explore=99.0) == 0.85


def test_boltzmann_allocation_nonempty_budget():
    allocation = boltzmann_allocation(
        [0.2, 0.8],
        allocation_mass_per_iteration=3,
        max_children_per_iteration=5,
        node_ids=["a", "b"],
        temperature=1.0,
    )
    assert sum(allocation) >= 1
    assert len(allocation) == 2


def test_zero_temperature_boltzmann_concentrates_on_unique_maximum():
    assert boltzmann_allocation(
        [0.2, 0.9, 0.4],
        allocation_mass_per_iteration=3,
        max_children_per_iteration=5,
        node_ids=["a", "b", "c"],
        temperature=0.0,
    ) == [0, 3, 0]


def test_zero_temperature_tied_maxima_are_symmetric():
    assert boltzmann_allocation(
        [0.9, 0.9, 0.2],
        allocation_mass_per_iteration=2,
        max_children_per_iteration=5,
        node_ids=["a", "b", "c"],
        temperature=0.0,
    ) == [1, 1, 0]


def test_zero_temperature_excludes_near_but_nonmaximal_branch():
    assert boltzmann_allocation(
        [0.9, 0.9 - 1e-12],
        allocation_mass_per_iteration=2,
        max_children_per_iteration=5,
        node_ids=["a", "b"],
        temperature=0.0,
    ) == [2, 0]


def test_discretize_allocation_uses_round_half_up_below_one():
    assert discretize_allocation([0.5], [1.0], ["a"], max_children_per_iteration=5) == [1]


def test_discretize_allocation_matches_normative_example():
    allocation = discretize_allocation(
        [0.7, 0.6, 0.3, 1.4],
        [0.7, 0.6, 0.3, 1.4],
        ["a", "b", "c", "d"],
        max_children_per_iteration=5,
    )
    assert allocation == [1, 1, 0, 2]
    assert sum(allocation) == 4


def test_hard_cap_trims_six_equal_tentative_children_to_five():
    allocation = discretize_allocation(
        [0.5] * 6,
        [1.0] * 6,
        ["f", "e", "d", "c", "b", "a"],
        max_children_per_iteration=5,
    )
    assert sum(allocation) == 5
    assert dict(zip(["f", "e", "d", "c", "b", "a"], allocation)) == {
        "a": 1,
        "b": 1,
        "c": 1,
        "d": 1,
        "e": 1,
        "f": 0,
    }


def test_allocate_frontier_is_invariant_to_input_order_by_node_id():
    nodes = [SearchNode(node_id=node_id, claim=node_id, score=0.5) for node_id in "fedcba"]
    forward = allocate_frontier(
        nodes,
        allocation_mass_per_iteration=3,
        max_children_per_iteration=5,
    )
    reverse = allocate_frontier(
        list(reversed(nodes)),
        allocation_mass_per_iteration=3,
        max_children_per_iteration=5,
    )
    assert {item.node_id: item.expansion_budget for item in forward} == {
        item.node_id: item.expansion_budget for item in reverse
    }
    assert sum(item.expansion_budget for item in forward) <= 5


def test_higher_sd_changes_actual_ucb_allocation_support():
    nodes = [
        SearchNode(node_id="a", claim="A", score=0.5, uncertainty=0.1),
        SearchNode(node_id="b", claim="B", score=0.5, uncertainty=0.4),
    ]
    result = allocate_frontier(
        nodes,
        allocation_mass_per_iteration=4,
        max_children_per_iteration=5,
        temperature=0.25,
    )
    by_id = {item.node_id: item for item in result}
    assert by_id["b"].ucb_score > by_id["a"].ucb_score
    assert by_id["b"].expansion_budget >= by_id["a"].expansion_budget


def test_allocate_frontier():
    nodes = [
        SearchNode(node_id="a", claim="A", score=0.7, uncertainty=0.2),
        SearchNode(node_id="b", claim="B", score=0.4, uncertainty=0.8),
    ]
    result = allocate_frontier(
        nodes,
        allocation_mass_per_iteration=3,
        max_children_per_iteration=5,
    )
    assert len(result) == 2
    assert all(r.expansion_budget >= 0 for r in result)


def test_boltzmann_probabilities_finite_and_zero_temperature():
    assert boltzmann_probabilities([], temperature=1.0) == []

    probs = boltzmann_probabilities([1.0, 2.0, 2.0], temperature=0.5)
    expected_denom = math.exp(-2.0) + 2.0
    assert probs == pytest.approx(
        [math.exp(-2.0) / expected_denom, 1.0 / expected_denom, 1.0 / expected_denom]
    )
    assert sum(probs) == pytest.approx(1.0)

    # Exact T <= 0 limit concentrates uniformly on exact maximizers only.
    assert boltzmann_probabilities([0.9, 0.9, 0.9 - 1e-12], temperature=0.0) == [0.5, 0.5, 0.0]
    assert boltzmann_probabilities([0.1, 0.5, 0.2], temperature=-1.0) == [0.0, 1.0, 0.0]

    with pytest.raises(ValueError, match="finite"):
        boltzmann_probabilities([0.1, float("nan")], temperature=1.0)
    with pytest.raises(ValueError, match="finite"):
        boltzmann_probabilities([0.1, 0.2], temperature=float("inf"))


def test_select_next_index_and_validation():
    probs = [0.2, 0.5, 0.3]
    assert select_next_index(probs, 0.0) == 0
    assert select_next_index(probs, 0.199999) == 0
    # right-side searchsorted places exact boundary q=0.2 in bin 1 and q=0.7 in bin 2.
    assert select_next_index(probs, 0.2) == 1
    assert select_next_index(probs, 0.7) == 2
    assert select_next_index(probs, 0.999999) == 2
    # Unnormalized positive weights normalize internally.
    assert select_next_index([2.0, 5.0, 3.0], 0.5) == 1

    with pytest.raises(ValueError, match="non-empty 1D"):
        select_next_index([], 0.5)
    with pytest.raises(ValueError, match="nonnegative"):
        select_next_index([0.5, -0.1], 0.5)
    with pytest.raises(ValueError, match="positive total mass"):
        select_next_index([0.0, 0.0], 0.5)
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        select_next_index(probs, 1.0)
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        select_next_index(probs, -0.01)


def test_derive_selection_quantile_is_deterministic_and_in_unit_interval():
    q1 = derive_selection_quantile(run_id="run-1", iteration=1, graph_revision=0)
    q1_again = derive_selection_quantile(run_id="run-1", iteration=1, graph_revision=0)
    q2 = derive_selection_quantile(run_id="run-1", iteration=2, graph_revision=0)
    q_rev = derive_selection_quantile(run_id="run-1", iteration=1, graph_revision=1)
    q_run = derive_selection_quantile(run_id="run-2", iteration=1, graph_revision=0)

    assert q1 == q1_again
    assert 0.0 <= q1 < 1.0
    assert 0.0 <= q2 < 1.0
    assert len({q1, q2, q_rev, q_run}) == 4


def test_allocate_one_action_frontier_selects_by_quantile_and_respects_caps():
    assert allocate_one_action_frontier(
        [], max_children_per_iteration=1, temperature=1.0, selection_quantile=0.5
    ) == ([], {}, None)

    nodes = [
        SearchNode(node_id="a", claim="A", score=0.2, uncertainty=0.1, status="frontier"),
        SearchNode(node_id="b", claim="B", score=0.8, uncertainty=0.1, status="frontier"),
        SearchNode(node_id="closed", claim="C", score=1.0, uncertainty=1.0, status="closed"),
    ]
    zero_allocs, zero_probs, zero_selected = allocate_one_action_frontier(
        nodes, max_children_per_iteration=0, temperature=1.0, selection_quantile=0.5
    )
    assert zero_selected is None
    assert [a.expansion_budget for a in zero_allocs] == [0, 0]
    assert set(zero_probs) == {"a", "b"}

    # Low quantile picks non-argmax node "a".
    allocs, probs, selected = allocate_one_action_frontier(
        nodes, max_children_per_iteration=5, temperature=1.0, selection_quantile=0.05
    )
    expected_probs = boltzmann_probabilities([0.3, 0.9], temperature=1.0)
    assert selected == "a"
    assert probs == {"a": pytest.approx(expected_probs[0]), "b": pytest.approx(expected_probs[1])}
    assert {a.node_id: a.expansion_budget for a in allocs} == {"a": 1, "b": 0}

    # allocation_metric="score" ignores uncertainty.
    score_allocs, score_probs, score_selected = allocate_one_action_frontier(
        nodes,
        max_children_per_iteration=1,
        temperature=1.0,
        selection_quantile=0.95,
        allocation_metric="score",
    )
    expected_score_probs = boltzmann_probabilities([0.2, 0.8], temperature=1.0)
    assert score_selected == "b"
    assert score_probs == {
        "a": pytest.approx(expected_score_probs[0]),
        "b": pytest.approx(expected_score_probs[1]),
    }
    assert {a.node_id: a.expansion_budget for a in score_allocs} == {"a": 0, "b": 1}


def test_boltzmann_allocation_seven_equal_scores_avoids_zero_slot_collapse():
    ids = [str(i) for i in range(7)]
    forward = boltzmann_allocation([1.0] * 7, 3, 5, ids, temperature=1.0)
    reversed_counts = boltzmann_allocation(
        [1.0] * 7, 3, 5, list(reversed(ids)), temperature=1.0
    )
    assert forward == [1, 1, 1, 0, 0, 0, 0]
    assert sum(forward) == 3
    assert dict(zip(ids, forward)) == dict(zip(reversed(ids), reversed_counts))

