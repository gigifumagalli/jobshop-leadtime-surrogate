"""Part 2, money: what does a shop earn when demand grows, and how much may its equipment cost?

Every point is a steady year at one demand level, compared with today's shop at the same demand.
Sold orders = the smaller of demand and limit, so room that nobody orders is worth nothing.

Known costs (examples for a real plant to replace): 307,000 EUR a year for one position staffed around the clock,
75,000 EUR once for faster changeovers, 57,000 EUR once for faster repairs of the test stand. Costs that are paid once are spread over
5 years at 12 % interest. Margin: 4,300 EUR per order, second version 8,550.
Not known: the price of a machine, of a test stand and of projects that make assembly or the test faster. For them the
result is a budget: the highest total price at which the shop is still as good as the best shop that needs none of them.
Only the search of investment_search.py, which has to rank shops, uses a placeholder for the assembly project.
"""
import numpy as np

DEMAND_TODAY = 3.44
ORDERS_TODAY = DEMAND_TODAY * 365
POSITION, CHANGEOVERS, REPAIRS = 307_000, 75_000, 57_000
ASSEMBLY_PROJECT = 75_000  # placeholder for assembly 10 % faster, as large as the changeover project
MARGIN, MARGIN_HIGH = 4_300, 8_550
YEARS, INTEREST = 5, 0.12
SPREAD = INTEREST / (1 - (1 + INTEREST) ** -YEARS)  # yearly cost of 1 EUR paid once


def extra_orders(limit: float, limit_today: float, growth: np.ndarray) -> np.ndarray:
    """Orders a year that this shop ships and today's shop cannot take."""
    demand = DEMAND_TODAY * (1 + np.asarray(growth, dtype=float))
    return 365 * (np.minimum(demand, limit) - np.minimum(demand, limit_today))


def yearly_cost(shop: dict) -> float:
    """Known costs a year of a shop, beyond today's shop with 3 fitters and 1 technician."""
    positions = shop["crew_size"] - 3 + shop["n_testers"] - 1
    # a project that saves half the time of the full one costs half: an assumption
    once = CHANGEOVERS * (2.0 - shop.get("changeover_h", 2.0)) / 0.8 + REPAIRS * (9.0 - shop.get("testbay_mttr_h", 9.0)) / 2.25
    return POSITION * positions + SPREAD * once


def needs_unknown_price(shop: dict) -> bool:
    return (shop["n_machines"] > 2 or shop["n_testbays"] > 1
            or any(shop.get(f, 1.0) < 1 for f in ("machining_factor", "assembly_factor", "test_factor")))


def yearly_result(shop: dict, limit: float, limit_today: float, growth: np.ndarray, margin: float = MARGIN) -> np.ndarray:
    """Margin of the extra orders minus the known costs, EUR a year."""
    return margin * extra_orders(limit, limit_today, growth) - yearly_cost(shop)


def budget(shop: dict, limit: float, others: list, limit_today: float, growth: np.ndarray, margin: float = MARGIN) -> np.ndarray:
    """Highest total price, paid once, at which the shop is as good as the best of `others` (shop, limit) or doing nothing.
    Below zero the shop is worse even if the items without a price were free."""
    best = np.max([np.zeros(np.shape(growth))] + [yearly_result(s, lim, limit_today, growth, margin) for s, lim in others], axis=0)
    return (yearly_result(shop, limit, limit_today, growth, margin) - best) / SPREAD
