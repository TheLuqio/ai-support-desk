"""Read the fictional shop data (policies, products, orders) and the test tickets."""
import json
import re
from datetime import date, timedelta

from pipeline.config import project_path

POLICY_FILES = ["shipping.md", "returns.md", "warranty.md", "payment.md", "eu_rules.md"]
SECTION_ID = re.compile(r"^#+\s*\[([A-Z]+-\d+)\]", re.MULTILINE)
SECTION_HEADING = re.compile(r"^#+\s*\[([A-Z]+-\d+)\][ \t]*(.*)$", re.MULTILINE)
RETURN_WINDOW_DAYS = 30

REFUND_DAYS = 14
LEGAL_GUARANTEE_YEARS = 2
SHOP_WARRANTY_YEARS = 3
PAYMENT_HOLD_DAYS = 7
DAMAGE_REPORT_DAYS = 7
DELIVERY_WORKING_DAYS = {
    "NL": (1, 2), "BE": (2, 3), "DE": (2, 3), "LU": (2, 3),
}
OTHER_EU_WORKING_DAYS = (3, 6)
EU_COUNTRIES = {
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE", "IT",
    "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE",
}


def _read_json(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_policies() -> dict[str, str]:
    shop_dir = project_path("shop_dir")
    return {name: (shop_dir / name).read_text(encoding="utf-8") for name in POLICY_FILES}


def section_ids(policies: dict[str, str]) -> list[str]:
    return [sid for text in policies.values() for sid in SECTION_ID.findall(text)]


def load_sections() -> dict[str, str]:
    """Return {section ID: 'title. text'} for every numbered policy section."""
    sections = {}
    for text in load_policies().values():
        headings = list(SECTION_HEADING.finditer(text))
        for i, heading in enumerate(headings):
            end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
            body = text[heading.end():end].strip()
            sections[heading.group(1)] = f"{heading.group(2).strip()}. {body}"
    return sections


def _fmt(value) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _working_days_between(start: date, end: date) -> int:
    days, current = 0, start
    while current < end:
        current += timedelta(days=1)
        if current.weekday() < 5:
            days += 1
    return days


def _add_working_days(start: date, days: int) -> date:
    current = start
    while days > 0:
        current += timedelta(days=1)
        if current.weekday() < 5:
            days -= 1
    return current


def _add_years(start: date, years: int) -> date:
    try:
        return start.replace(year=start.year + years)
    except ValueError:
        return start.replace(year=start.year + years, day=28)


def _deadline_lines(order: dict) -> list[str]:
    """Deadlines computed from the order and the policies (only when their dates exist)."""
    lines = []
    if order.get("return_received"):
        due = date.fromisoformat(order["return_received"]) + timedelta(days=REFUND_DAYS)
        lines.append(f"refund_due_by (computed, return received + {REFUND_DAYS} days): {due}")
    if order.get("shipped_date") and order.get("country") in EU_COUNTRIES:
        shipped = date.fromisoformat(order["shipped_date"])
        low, high = DELIVERY_WORKING_DAYS.get(order["country"], OTHER_EU_WORKING_DAYS)
        lines.append(f"delivery_estimate_earliest (computed, dispatch + {low} working days): "
                     f"{_add_working_days(shipped, low)}")
        lines.append(f"delivery_estimate_latest (computed, dispatch + {high} working days): "
                     f"{_add_working_days(shipped, high)}")
    if order.get("delivered_date"):
        delivered = date.fromisoformat(order["delivered_date"])
        lines.append(f"legal_guarantee_end (computed, delivery date + {LEGAL_GUARANTEE_YEARS} years): "
                     f"{_add_years(delivered, LEGAL_GUARANTEE_YEARS)}")
        electrical_ids = {p["id"] for p in load_products() if p.get("electrical")}
        electrical = [i["name"] for i in order.get("items", []) if i["product_id"] in electrical_ids]
        if electrical:
            lines.append(f"shop_warranty_end (computed, delivery date + {SHOP_WARRANTY_YEARS} years, "
                         f"electrical items: {', '.join(electrical)}): "
                         f"{_add_years(delivered, SHOP_WARRANTY_YEARS)}")
        lines.append(f"damage_report_deadline (computed, delivery date + {DAMAGE_REPORT_DAYS} days): "
                     f"{delivered + timedelta(days=DAMAGE_REPORT_DAYS)}")
    if order.get("payment_method") == "bank transfer" and order.get("order_date"):
        hold_end = date.fromisoformat(order["order_date"]) + timedelta(days=PAYMENT_HOLD_DAYS)
        lines.append(f"payment_hold_end (computed, order date + {PAYMENT_HOLD_DAYS} days): {hold_end}")
    return lines


def order_lines(order: dict, today: str) -> list[str]:
    """The order as quotable 'key: value' lines, plus dates and deadlines computed from `today`."""
    lines = []
    for key, value in order.items():
        if key == "items":
            for i, item in enumerate(value):
                lines += [f"items[{i}].{k}: {_fmt(v)}" for k, v in item.items()]
        elif isinstance(value, dict):
            lines += [f"{key}.{k}: {_fmt(v)}" for k, v in value.items()]
        else:
            lines.append(f"{key}: {_fmt(value)}")

    now = date.fromisoformat(today)
    lines.append(f"today (computed): {today}")
    lines.append(f"days_since_order (computed): {(now - date.fromisoformat(order['order_date'])).days}")
    if order.get("delivered_date"):
        delivered = date.fromisoformat(order["delivered_date"])
        window_end = delivered + timedelta(days=RETURN_WINDOW_DAYS)
        lines.append(f"days_since_delivery (computed): {(now - delivered).days}")
        lines.append(f"return_window_end (computed, delivery date + {RETURN_WINDOW_DAYS} days): {window_end}")
    elif order.get("shipped_date"):
        shipped = date.fromisoformat(order["shipped_date"])
        lines.append(f"working_days_since_dispatch (computed): {_working_days_between(shipped, now)}")
    return lines + _deadline_lines(order)


def load_products() -> list[dict]:
    return _read_json(project_path("shop_dir") / "products.json")["products"]


def load_orders() -> list[dict]:
    return _read_json(project_path("shop_dir") / "orders.json")["orders"]


def get_order(order_id: str | None) -> dict | None:
    if not order_id:
        return None
    wanted = order_id.strip().upper()
    return next((o for o in load_orders() if o["order_id"] == wanted), None)


def load_tickets() -> list[dict]:
    return _read_json(project_path("tickets"))["tickets"]


def get_ticket(ticket_id: str) -> dict:
    for ticket in load_tickets():
        if ticket["id"] == ticket_id:
            return ticket
    raise KeyError(f"Unknown ticket id: {ticket_id}")
