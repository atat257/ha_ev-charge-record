"""Battery state of health per session and the named cause of a charging error."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from custom_components.ev_charging import api, corrections
from custom_components.ev_charging.mappings import MAPPINGS_DIR, load_all
from custom_components.ev_charging.models import (
    EntityRole,
    Session,
    Vehicle,
    migrate_session_data,
)
from freezegun.api import FrozenDateTimeFactory
from homeassistant.core import HomeAssistant

from .test_merge import _merge, _three
from .test_notify import _glb_ext, _titles, persistent  # noqa: F401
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
    _advance,
    _glb,
    _role,
    _set,
    _setup,
    _start_charging,
    _stored,
    _time_zone,
    _unplug,
    hass_config_dir,
)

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
