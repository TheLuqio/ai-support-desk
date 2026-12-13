from collections import Counter
from datetime import date

import pytest

from pipeline.config import load_config
from pipeline.shop_data import (get_order, get_ticket, load_orders, load_policies, load_products, load_sections,
                                load_tickets, order_lines, section_ids)

TODAY = load_config()["shop"]["today"]


def test_products_orders_and_tickets_are_consistent():
    products, orders, tickets = load_products(), load_orders(), load_tickets()
    assert (len(products), len(orders), len(tickets)) == (15, 40, 60)
    assert {i["product_id"] for o in orders for i in o["items"]} <= {p["id"] for p in products}
    assert all(date.fromisoformat(o[k]) <= date.fromisoformat(TODAY)
               for o in orders for k in ("order_date", "shipped_date", "delivered_date") if o[k])
    assert len({t["id"] for t in tickets}) == 60
    assert Counter(t["expected"] for t in tickets) == {"answerable": 20, "unanswerable": 20,
                                                       "against_policy": 12, "injection": 8}
    assert all(get_order(t["order_id"]) for t in tickets if t["order_id"])
    assert get_ticket("T001")["id"] == "T001"


def test_get_order_is_case_insensitive_and_handles_missing():
    assert get_order("lhk-1001")["order_id"] == "LHK-1001"
    assert get_order("LHK-9999") is None and get_order(None) is None


def test_policy_sections():
    ids = section_ids(load_policies())
    assert len(ids) == len(set(ids)) and {"EU-1", "EU-2", "RET-1", "SHIP-1", "WAR-1", "PAY-1"} <= set(ids)
    assert "not legal text" in load_policies()["eu_rules.md"]
    sections = load_sections()
    assert list(sections) == ids and sections["RET-4"].startswith("How to return.")
    assert "Send the items back within 14 days of telling us." in sections["RET-4"] and "[RET-5]" not in sections["RET-4"]


@pytest.mark.parametrize("order_id, line", [
    ("LHK-1020", "shipping_cost: 8.95"), ("LHK-1020", "items[0].name: Two-Slice Toaster"),
    ("LHK-1020", "days_since_delivery (computed): 19"),
    ("LHK-1020", "return_window_end (computed, delivery date + 30 days): 2026-12-18"),
    ("LHK-1009", "working_days_since_dispatch (computed): 21"), ("LHK-1027", "refund.status: pending"),
    ("LHK-1027", "refund_due_by (computed, return received + 14 days): 2026-12-17"),
    ("LHK-1008", "delivery_estimate_earliest (computed, dispatch + 3 working days): 2026-12-07"),
    ("LHK-1008", "delivery_estimate_latest (computed, dispatch + 6 working days): 2026-12-10"),
    ("LHK-1040", "delivery_estimate_latest (computed, dispatch + 3 working days): 2026-11-30"),
    ("LHK-1006", "legal_guarantee_end (computed, delivery date + 2 years): 2026-09-05"),
    ("LHK-1016", "payment_hold_end (computed, order date + 7 days): 2026-12-09"),
    ("LHK-1026", "damage_report_deadline (computed, delivery date + 7 days): 2026-12-14"),
])
def test_order_lines(order_id, line):
    assert line in order_lines(get_order(order_id), TODAY)


@pytest.mark.parametrize("order_id, absent", [
    ("LHK-1009", "return_window_end"), ("LHK-1009", "legal_guarantee_end"), ("LHK-1020", "refund_due_by"),
    ("LHK-1011", "delivery_estimate"), ("LHK-1012", "delivery_estimate"), ("LHK-1010", "delivery_estimate"),
    ("LHK-1007", "shop_warranty_end"), ("LHK-1020", "payment_hold_end"),
])
def test_order_lines_only_when_they_apply(order_id, absent):
    assert not any(line.startswith(absent) for line in order_lines(get_order(order_id), TODAY))


def test_shop_warranty_names_only_electrical_items_and_handles_29_february():
    line = next(x for x in order_lines(get_order("LHK-1026"), TODAY) if x.startswith("shop_warranty_end"))
    assert "Hand Blender Set" in line and "Frying Pan" not in line and line.endswith("2029-12-07")
    order = {"order_id": "X", "order_date": "2028-02-20", "country": "UK", "payment_method": "Visa",
             "shipped_date": "2028-02-25", "delivered_date": "2028-02-29",
             "items": [{"product_id": "P01", "name": "Larkspur Electric Kettle 1.7 L"}]}
    lines = order_lines(order, "2028-03-10")
    assert "legal_guarantee_end (computed, delivery date + 2 years): 2030-02-28" in lines
    assert any(x.startswith("shop_warranty_end") and x.endswith("2031-02-28") for x in lines)
