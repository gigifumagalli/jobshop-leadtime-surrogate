"""The load formula is shared by the design, the training and the service: it must keep giving the same numbers."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jobshop_surrogate.features import INPUTS, LOADS, add_loads, add_queues

TABLE = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "processed" / "training_table.csv")


def test_loads_match_the_training_table():
    columns = [*LOADS, "load_corrected"]
    new = add_loads(TABLE[INPUTS])
    assert np.allclose(new[columns], TABLE[columns], atol=2e-4)  # the table was calculated from rounded values


def test_queue_term_by_hand():
    shop = pd.DataFrame({"load_machining": [0.5], "load_testbay": [0.8], "load_crew": [0.9]})
    queues = add_queues(shop)[["queue_machining", "queue_testbay", "queue_crew"]].iloc[0]
    assert np.allclose(np.exp(queues), [2, 5, 10])  # 1 / (1 - load)


def test_one_shop_gives_the_same_as_the_whole_table():
    one = add_queues(add_loads(TABLE.loc[[7], INPUTS]))
    everything = add_queues(add_loads(TABLE[INPUTS]))
    pd.testing.assert_frame_equal(one, everything.loc[[7]])


def test_overloaded_shop_is_refused():
    shop = TABLE.loc[[0], INPUTS].assign(demand_per_day=10.0)
    with pytest.raises(ValueError, match="100%"):
        add_queues(add_loads(shop))
