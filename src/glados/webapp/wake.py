"""What the phone app needs to wake this PC with a Wake-on-LAN magic packet.

The app fetches it while the PC is on and keeps it; when the PC sleeps or is off, the app
broadcasts the packet on the home network (or sends it to the router's WoL relay).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import ipaddress
import socket
import sys
from typing import Any

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


@contextmanager
def stay_awake() -> Iterator[None]:
    """Keep the PC from sleeping (the screen may stay off) while the calling thread is inside.

    A Wake-on-LAN wake is "unattended": without this, Windows puts the PC back to sleep after
    about two minutes even though the phone is talking to GLaDOS.
    """
    if sys.platform != "win32":
        yield
        return
    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        kernel32.SetThreadExecutionState(_ES_CONTINUOUS)


def _local_ipv4() -> str | None:
    """The address this PC uses to reach the internet (no packet is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))
            return str(probe.getsockname()[0])
        except OSError:
            return None


def wake_target() -> dict[str, Any]:
    """MAC address and subnet broadcast of the interface on the default route."""
    try:
        import psutil
    except ImportError:
        return {"available": False}
    ip = _local_ipv4()
    if ip is None:
        return {"available": False}
    for addresses in psutil.net_if_addrs().values():
        ipv4 = next((a for a in addresses if a.family == socket.AF_INET and a.address == ip), None)
        mac = next((a.address for a in addresses if a.family == psutil.AF_LINK), None)
        if ipv4 is None or not mac:
            continue
        broadcast = ipv4.broadcast
        if not broadcast and ipv4.netmask:
            broadcast = str(ipaddress.IPv4Network(f"{ip}/{ipv4.netmask}", strict=False).broadcast_address)
        return {
            "available": True,
            "mac": mac.replace("-", ":").upper(),
            "ip": ip,
            "broadcast": broadcast or "255.255.255.255",
        }
    return {"available": False}
