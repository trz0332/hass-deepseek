"""The DeepSeek AI integration."""

from __future__ import annotations

import logging

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant

from .const import DOMAIN

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up DeepSeek AI from a config entry."""
    # Store API key in runtime data for easy access
    entry.runtime_data = entry.data[CONF_API_KEY]

    # Forward the setup to the conversation platform
    await hass.config_entries.async_forward_entry_setups(entry, ["conversation"])

    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry."""
    return await hass.config_entries.async_unload_platforms(entry, ["conversation"])