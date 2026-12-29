"""Tests for complete deletion, reloads during finalizing, concurrent corrections and inputs."""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import pytest
import voluptuous as vol
from custom_components.ev_charging import corrections, geocoding, resolver
from custom_components.ev_charging.const import (
    ATTR_CONFIRM,
    DOMAIN,
    SERVICE_DELETE_ALL_DATA,
)
from custom_components.ev_charging.models import HubSettings, Vehicle
from custom_components.ev_charging.store import SessionYearStore
from custom_components.ev_charging.transfer import TransferError, parse_export
from freezegun.api import FrozenDateTimeFactory
from homeassistant.core import Context, HomeAssistant, State
from pytest_homeassistant_custom_component.common import MockUser, async_fire_time_changed
from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

from tests.test_session_correction import SESSION_ID, _add_vehicle, _session, _store_year
from tests.test_session_manager import (
    CHARGING_AC,
    GLB_CHARGE,
    GLB_TRACKER,
    PLUG,
    POWER,
    TOTAL,
    UNPLUGGED,
    _advance,
    _glb,
    _glb_ext,
    _hub,
    _set,
    _setup,
    _start_charging,
    _stored,
)
from tests.test_transfer import _pure_file


@pytest.fixture
def hass_config_dir(hass_tmp_config_dir: str) -> str:
    """Use a private config dir, since these tests write real files."""
    return hass_tmp_config_dir


async def test_delete_all_data_removes_every_copy_of_the_data_files(hass: HomeAssistant) -> None:
    """Backup and set-aside copies go; other files stay."""
    await _setup(hass)
    storage = hass.config.path(".storage")
    copies = (
        "ev_charging.sessions_2025.v1.1.bak",
        "ev_charging.sessions_2026.import-20260101T000000.bak",
        "ev_charging.runtime.v1.1.bak",
        "ev_charging.journal.v1.1.bak",
        "ev_charging.sessions_2026.corrupt.2026-01-01T00:00:00+00:00".replace(":", "-"),
    )
    others = ("core.config.bak", "ev_charging_other.sessions_2026.v1.1.bak")

    def _create() -> None:
        os.makedirs(storage, exist_ok=True)
        for name in (*copies, *others):
            open(os.path.join(storage, name), "w", encoding="utf-8").close()

    await hass.async_add_executor_job(_create)
    user = MockUser(is_owner=True).add_to_hass(hass)

    await hass.services.async_call(
        DOMAIN,
        SERVICE_DELETE_ALL_DATA,
        {ATTR_CONFIRM: True},
        blocking=True,
        context=Context(user_id=user.id),
    )

    remaining = set(await hass.async_add_executor_job(os.listdir, storage))
    assert not remaining & set(copies)
    assert set(others) <= remaining


async def test_a_reload_while_the_session_is_written_stores_it_once(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """Unloading waits for the write, so the session is not restored and written again."""
    entry, _manager = await _setup(hass, vehicles=(_glb(),))
    await _start_charging(hass, freezer)
    await _set(hass, TOTAL, "101.0", "kWh")
    await _set(hass, POWER, "0", "kW")
    await _set(hass, PLUG, UNPLUGGED)

    started, release = asyncio.Event(), asyncio.Event()
    original = SessionYearStore.async_update

    async def _slow(store: SessionYearStore, update: Any) -> None:
        started.set()
        await release.wait()
        await original(store, update)

    with patch.object(SessionYearStore, "async_update", _slow):
        freezer.tick(3)
        async_fire_time_changed(hass)
        await started.wait()
        reload = hass.async_create_task(hass.config_entries.async_reload(entry.entry_id))
        for _ in range(20):
            await asyncio.sleep(0)
        assert not reload.done()
        release.set()
        await reload
        await hass.async_block_till_done()
    await _advance(hass, freezer, 10)

    assert len(await _stored(hass)) == 1


async def test_a_reload_during_the_address_lookup_stores_the_session_once(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """The unloaded manager writes nothing once the lookup returns."""
    release = asyncio.Event()
    calls = 0

    async def _fetch(*_args: Any, **_kwargs: Any) -> str | None:
        nonlocal calls
        calls += 1
        if calls == 1:
            return None
        await release.wait()
        return "Teststrasse 1, 12345 Testort"

    with (
        patch.object(geocoding, "_async_fetch", _fetch),
        patch.object(geocoding, "GEOCODING_MIN_INTERVAL_S", 0),
    ):
        entry, _manager = await _setup(
            hass,
            vehicles=(_glb_ext(),),
            hub=_hub(geocoding_enabled=True, geocoding_contact="test@example.invalid"),
        )
        hass.states.async_set(GLB_TRACKER, "not_home", {"latitude": 48.1, "longitude": 11.6})
        await _set(hass, GLB_CHARGE, CHARGING_AC)
        hass.states.async_set(GLB_CHARGE, "3")
        for _ in range(20):
            await asyncio.sleep(0)
        assert calls == 2
        await hass.config_entries.async_reload(entry.entry_id)
        release.set()
        await hass.async_block_till_done()
        await _advance(hass, freezer, 10)

    assert len(await _stored(hass)) == 1


async def test_a_change_made_while_the_vehicle_is_corrected_survives(hass: HomeAssistant) -> None:
    """The correction applies to the session as it is when written."""
    _add_vehicle(hass, Vehicle(id="v002", name="EQB", capacity_kwh=70.5))
    await _store_year(hass, 2026, [_session()])

    async def _meanwhile(*_args: Any) -> None:
        await SessionYearStore(hass, 2026).async_update(
            lambda sessions: [replace(item, note="meanwhile") for item in sessions]
        )

    with patch.object(corrections, "async_role_history_number", _meanwhile):
        updated = await corrections.async_correct_vehicle(hass, SESSION_ID, "v002")

    assert updated.note == "meanwhile"
    assert updated.vehicle_id == "v002"


async def test_a_session_deleted_meanwhile_is_reported_as_not_found(hass: HomeAssistant) -> None:
    """A correction never brings back a deleted session."""
    _add_vehicle(hass, Vehicle(id="v002", name="EQB", capacity_kwh=70.5))
    await _store_year(hass, 2026, [_session()])

    async def _delete(*_args: Any) -> None:
        await SessionYearStore(hass, 2026).async_save([])

    with (
        patch.object(corrections, "async_role_history_number", _delete),
        pytest.raises(corrections.SessionNotFoundError),
    ):
        await corrections.async_correct_vehicle(hass, SESSION_ID, "v002")

    assert await _stored(hass) == []


@pytest.mark.parametrize("value", ["inf", "-inf", "nan", float("inf")])
def test_infinite_numbers_are_refused_by_services_and_commands(value: Any) -> None:
    with pytest.raises(vol.Invalid):
        corrections.NON_NEGATIVE(value)


@pytest.mark.parametrize("value", ["inf", "-inf", "nan"])
def test_infinite_source_values_are_not_read(value: str) -> None:
    assert resolver.read_number(State("sensor.x", value), None, None) is None


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_an_import_with_an_infinite_number_is_refused(value: float) -> None:
    data = _pure_file()
    data["sessions"]["2026"][0]["cost"] = value
    with pytest.raises(TransferError):
        parse_export(data)


@pytest.mark.parametrize("url", ["ftp://example.invalid", "file:///etc/passwd", "http://["])
def test_an_import_checks_the_geocoding_url_only_while_geocoding_is_on(url: str) -> None:
    data = _pure_file()
    data["config"]["main"].update(HubSettings(geocoding_enabled=True, geocoding_url=url).to_dict())
    with pytest.raises(TransferError):
        parse_export(data)

    data["config"]["main"]["geocoding_enabled"] = False
    parse_export(data)


async def test_the_log_of_a_failed_lookup_holds_no_coordinates(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker, caplog: pytest.LogCaptureFixture
) -> None:
    url = "https://example.invalid/reverse"
    aioclient_mock.get(url, exc=RuntimeError(f"{url}?lat=48.10000&lon=11.60000"))
    caplog.set_level(logging.DEBUG, logger="custom_components.ev_charging")

    assert (
        await geocoding._async_fetch(
            hass, url=url, contact="test@example.invalid", latitude=48.1, longitude=11.6
        )
        is None
    )

    logged = "\n".join(
        record.getMessage() + str(record.exc_info or "")
        for record in caplog.records
        if record.name.startswith("custom_components.ev_charging")
    )
    assert "RuntimeError" in logged
    assert "48.1" not in logged
