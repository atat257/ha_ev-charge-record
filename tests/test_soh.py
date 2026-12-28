"""Battery state of health per session and the named cause of a charging error."""

from __future__ import annotations

import json
import os
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from custom_components.ev_charging import api, corrections
from custom_components.ev_charging.const import store_key_sessions
from custom_components.ev_charging.mappings import MAPPINGS_DIR, load_all
from custom_components.ev_charging.models import (
    EntityRole,
    Session,
    Vehicle,
    migrate_session_data,
)
from custom_components.ev_charging.store import SessionYearStore
from custom_components.ev_charging.transfer import build_export, parse_export
from freezegun.api import FrozenDateTimeFactory
from homeassistant.core import HomeAssistant, State

from .test_merge import _merge, _three
from .test_notify import _titles, persistent  # noqa: F401
from .test_session_correction import (
    SESSION_ID,
    _add_vehicle,
    _mock_history,
    _session,
    _store_year,
)
from .test_session_manager import (  # noqa: F401
    CARD,
    GLB_CARD,
    GLB_CHARGE,
    GLB_REPORTED,
    GLB_SOC,
    _advance,
    _eqb,
    _glb,
    _glb_ext,
    _role,
    _run_late_card,
    _set,
    _setup,
    _start_charging,
    _stored,
    _time_zone,
    _unplug,
    hass_config_dir,
)
from .test_transfer import _pure_file

SOH = "sensor.glb_soh"
CAUSE = "sensor.glb_charging_error"


async def _home_session(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory, vehicle: dict[str, Any]
) -> Session:
    await _set(hass, SOH, "96.0", "%")
    await _setup(hass, vehicles=(vehicle,))
    await _start_charging(hass, freezer)
    await _set(hass, CARD, GLB_CARD)
    await _advance(hass, freezer, 20)
    await _set(hass, SOH, "50.0", "%")
    await _unplug(hass, freezer)
    (session,) = await _stored(hass)
    assert session.vehicle_id == "v001"
    return session


async def test_the_value_at_the_start_is_stored(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    session = await _home_session(hass, freezer, _glb(soh=_role(SOH, "%")))

    assert session.soh_pct == 96.0
    assert "soh_pct" not in session.open_fields


async def test_without_the_role_the_value_stays_empty(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    session = await _home_session(hass, freezer, _glb())

    assert session.soh_pct is None
    assert "soh_pct" not in session.open_fields


async def test_an_unavailable_sensor_leaves_the_value_empty(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    await _set(hass, SOH, "unavailable")
    await _setup(hass, vehicles=(_glb(soh=_role(SOH, "%")),))
    await _start_charging(hass, freezer)
    await _set(hass, CARD, GLB_CARD)
    await _advance(hass, freezer, 20)
    await _unplug(hass, freezer)

    (session,) = await _stored(hass)
    assert session.soh_pct is None


async def test_a_vehicle_correction_reads_the_new_vehicles_value(hass: HomeAssistant) -> None:
    _add_vehicle(
        hass,
        Vehicle(id="v002", name="EQB", capacity_kwh=70.5, soh=EntityRole(entity_id=SOH)),
    )
    await _store_year(hass, 2026, [_session(soh_pct=90.0)])

    with _mock_history({SOH: ("97", "%")}):
        updated = await corrections.async_correct_vehicle(hass, SESSION_ID, "v002")

    assert updated.soh_pct == 97.0
    assert "soh_pct" not in updated.open_fields


async def test_a_vehicle_correction_without_history_empties_the_value(
    hass: HomeAssistant,
) -> None:
    _add_vehicle(hass, Vehicle(id="v002", name="EQB", capacity_kwh=70.5))
    await _store_year(hass, 2026, [_session(soh_pct=90.0)])

    updated = await corrections.async_correct_vehicle(hass, SESSION_ID, "v002")

    assert updated.soh_pct is None


def test_a_merge_takes_the_value_of_the_earliest_session_even_if_empty() -> None:
    later, earliest, last = _three()
    later = Session.from_dict({**later.to_dict(), "soh_pct": 95.0})

    assert _merge([later, earliest, last]).soh_pct is None


def test_the_value_survives_a_round_trip_and_older_data_gets_none() -> None:
    session = _session(soh_pct=96.0)
    assert Session.from_dict(session.to_dict()).soh_pct == 96.0

    old = session.to_dict()
    del old["soh_pct"]
    assert migrate_session_data(old, 2) == {**old, "soh_pct": None}


def test_the_api_does_not_deliver_the_value() -> None:
    session = _session(soh_pct=96.0, plug_end="2026-09-05T19:00:00+02:00", odometer_km=1000)

    payload = api.session_payload(session, currency="EUR", include_address=True)

    assert "soh_pct" not in payload


def test_the_mapping_names_every_cause() -> None:
    values = load_all(MAPPINGS_DIR)["mbapi2020_mercedes_me"].role_values("charging_error")

    assert values["0"] == "no_error"
    assert values["4"] == "charge_type_unavailable"
    assert values["14"] == "neutral"
    assert values["27"] == "play_protection_active"


@pytest.mark.parametrize(
    ("raw", "line"),
    [
        ("8", "Vehicle message: Authorization failed"),
        ("0", None),
        ("14", None),
        ("99", None),
        ("unavailable", None),
    ],
)
async def test_the_error_notification_names_the_cause(
    hass: HomeAssistant,
    freezer: FrozenDateTimeFactory,
    persistent: MagicMock,  # noqa: F811
    raw: str,
    line: str | None,
) -> None:
    vehicle = {**_glb_ext(), "charging_error": {"entity_id": CAUSE}}
    await _set(hass, CAUSE, raw)
    await _setup(hass, vehicles=(vehicle,))
    await _set(hass, GLB_CHARGE, "6")
    await _advance(hass, freezer, 60)

    await _set(hass, GLB_CHARGE, "4")
    await _advance(hass, freezer, 6)

    assert _titles(persistent) == ["Charging error"]
    message = persistent.call_args.args[1]
    if line is None:
        assert "Vehicle message" not in message
    else:
        assert message.endswith(line)


async def test_the_value_changes_neither_energy_nor_cost(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    await _set(hass, SOH, "60.0", "%")
    await _setup(hass, vehicles=(_glb(soh=_role(SOH, "%")),))
    await _start_charging(hass, freezer)
    await _set(hass, CARD, GLB_CARD)
    await _advance(hass, freezer, 20)
    await _set(hass, GLB_SOC, "60", "%")
    await _unplug(hass, freezer)

    (session,) = await _stored(hass)
    assert session.soh_pct == 60.0
    assert session.energy_raw_kwh == pytest.approx(17.0)


async def test_an_external_session_stores_the_value_and_keeps_it_over_a_restart(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    await _set(hass, SOH, "96.0", "%")
    entry, _manager = await _setup(hass, vehicles=(_glb_ext(soh=_role(SOH, "%")),))
    await _set(hass, GLB_CHARGE, "6")
    await _advance(hass, freezer, 60)
    await _set(hass, SOH, "50.0", "%")

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    await _advance(hass, freezer, 60)
    await _set(hass, GLB_CHARGE, "3")
    await _advance(hass, freezer, 600)

    (session,) = await _stored(hass)
    assert session.location != "home"
    assert session.soh_pct == 96.0


async def test_a_late_assignment_reads_the_value_from_the_recorder(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _history(
        hass: HomeAssistant, start: Any, end: Any, entity_id: str, **kwargs: Any
    ) -> dict[str, list[State]]:
        if entity_id != SOH:
            return {}
        return {entity_id: [State(SOH, "95", {"unit_of_measurement": "%"})]}

    with patch(
        "custom_components.ev_charging.session_manager.history.state_changes_during_period",
        side_effect=_history,
    ):
        session, _ = await _run_late_card(
            hass,
            freezer,
            monkeypatch,
            GLB_REPORTED,
            vehicles=(_glb(soh=_role(SOH, "%")), _eqb()),
        )

    assert session.vehicle_id == "v001"
    assert session.soh_pct == 95.0


async def test_the_store_adds_the_field_once_and_keeps_a_copy(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    key = store_key_sessions(2026)
    old = _session(status="followup_open", open_fields=("cost",), charge_type="unknown").to_dict()
    del old["soh_pct"]
    content = {"version": 1, "minor_version": 2, "key": key, "data": {"sessions": [old]}}
    path = hass.config.path(".storage", key)

    def _write() -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(content, file)

    await hass.async_add_executor_job(_write)
    hass_storage[key] = content

    (loaded,) = await SessionYearStore(hass, 2026).async_load()

    assert loaded.to_dict() == {**old, "soh_pct": None}
    assert hass_storage[key]["minor_version"] == 3
    assert await hass.async_add_executor_job(os.path.exists, f"{path}.v1.2.bak")


@pytest.mark.parametrize("value", [96.0, None, "missing"])
def test_export_and_import_keep_the_value(value: float | str | None) -> None:
    data = _pure_file()
    item = data["sessions"]["2025"][0]
    if value == "missing":
        item.pop("soh_pct", None)
    else:
        item["soh_pct"] = value

    parsed = parse_export(data)
    rebuilt = build_export(
        main_data=parsed.main,
        subentries=[(sub.subentry_type, sub.title, sub.data) for sub in parsed.subentries],
        sessions={year: list(items) for year, items in parsed.sessions.items()},
        integration_version="0.0.0",
        exported_at="2026-12-22T10:00:00+01:00",
    )

    expected = None if value == "missing" else value
    assert rebuilt["sessions"]["2025"][0]["soh_pct"] == expected
