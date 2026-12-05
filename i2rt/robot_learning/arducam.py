"""Lock the wrist Arducam so its picture does not drift between frames.

The B0578 is a UVC camera. macOS AVFoundation does not expose its white balance or
exposure time, so the controls are sent on the USB device itself. Auto white balance
was on, which walks the colors as the arm moves. The exposure is manual and held at
three 120 Hz mains cycles (24.9 ms), inside one 30 fps frame, so office lights do not
beat against the shutter. Gain is fixed too: with it left at the camera's default the
picture is too dark to learn from.
"""

from __future__ import annotations

import ctypes
import logging
from ctypes import POINTER, Structure, byref, c_char_p, c_int32, c_uint8, c_uint16, c_uint32, c_void_p

logger = logging.getLogger(__name__)

_VENDOR = 0x0C45
_PRODUCT = 0x0578
# Matched to the overhead camera's gray table. The camera's own 4600 K auto result is yellow.
_WHITE_BALANCE_K = 3200
_HUE = 0
_SATURATION = 32
# 100 us units. 249 = 24.9 ms = three 120 Hz flicker periods, and still less than one 30 fps frame.
_EXPOSURE = 249
_GAIN = 64

_PU = 2
_CT = 1
_WB_TEMPERATURE = 0x0A
_WB_AUTO = 0x0B
_HUE_CONTROL = 0x02
_SATURATION_CONTROL = 0x03
_AE_MODE = 0x02
_EXPOSURE_ABS = 0x04
_GAIN_CONTROL = 0x04
_MANUAL_AE = 1


class _DevRequest(Structure):
    _fields_ = [
        ("bmRequestType", c_uint8),
        ("bRequest", c_uint8),
        ("wValue", c_uint16),
        ("wIndex", c_uint16),
        ("wLength", c_uint16),
        ("pData", c_void_p),
        ("wLenDone", c_uint32),
    ]


class _UUIDBytes(Structure):
    _fields_ = [(f"b{i}", c_uint8) for i in range(16)]


def _uuid(data: bytes) -> c_void_p:
    cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cf.CFUUIDGetConstantUUIDWithBytes.restype = c_void_p
    cf.CFUUIDGetConstantUUIDWithBytes.argtypes = [c_void_p, *([c_uint8] * 16)]
    return c_void_p(cf.CFUUIDGetConstantUUIDWithBytes(None, *data))


def _uuid_bytes(ref: c_void_p) -> _UUIDBytes:
    cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cf.CFUUIDGetUUIDBytes.restype = _UUIDBytes
    cf.CFUUIDGetUUIDBytes.argtypes = [c_void_p]
    return cf.CFUUIDGetUUIDBytes(ref)


def _cfstr(text: str) -> c_void_p:
    cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cf.CFStringCreateWithCString.restype = c_void_p
    cf.CFStringCreateWithCString.argtypes = [c_void_p, c_char_p, c_uint32]
    return c_void_p(cf.CFStringCreateWithCString(None, text.encode(), 0x08000100))


def _number(value: int) -> c_void_p:
    cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cf.CFNumberCreate.restype = c_void_p
    cf.CFNumberCreate.argtypes = [c_void_p, c_int32, POINTER(c_int32)]
    raw = c_int32(value)
    # kCFNumberSInt32Type == 3
    return c_void_p(cf.CFNumberCreate(None, 3, byref(raw)))


class _Arducam:
    """One seized USB device. Closes on ``close``."""

    def __init__(self, device: c_void_p) -> None:
        self._device = device
        table = ctypes.cast(device, POINTER(c_void_p))[0]
        slots = ctypes.cast(table, POINTER(c_void_p))
        request_type = ctypes.CFUNCTYPE(c_int32, c_void_p, POINTER(_DevRequest))
        self._request = request_type(slots[26])
        self._close = ctypes.CFUNCTYPE(c_int32, c_void_p)(slots[9])
        self._release = ctypes.CFUNCTYPE(c_uint32, c_void_p)(slots[3])

    def _transfer(self, request_type: int, request: int, selector: int, entity: int, payload: bytes) -> None:
        buf = ctypes.create_string_buffer(payload)
        req = _DevRequest(
            bmRequestType=request_type,
            bRequest=request,
            wValue=selector << 8,
            wIndex=entity << 8,
            wLength=len(payload),
            pData=ctypes.cast(buf, c_void_p),
        )
        err = self._request(self._device, byref(req))
        if err != 0:
            raise OSError(f"UVC control 0x{selector:02x} failed: 0x{err & 0xFFFFFFFF:08x}")

    def set_control(self, selector: int, entity: int, value: int, length: int) -> None:
        self._transfer(0x21, 0x01, selector, entity, value.to_bytes(length, "little"))

    def close(self) -> None:
        self._close(self._device)
        self._release(self._device)


def _open() -> _Arducam | None:
    iokit = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/IOKit.framework/IOKit")
    cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    iokit.IOServiceMatching.restype = c_void_p
    iokit.IOServiceMatching.argtypes = [c_char_p]
    match = iokit.IOServiceMatching(b"IOUSBDevice")
    cf.CFDictionarySetValue.argtypes = [c_void_p, c_void_p, c_void_p]
    cf.CFDictionarySetValue(match, _cfstr("idVendor"), _number(_VENDOR))
    cf.CFDictionarySetValue(match, _cfstr("idProduct"), _number(_PRODUCT))
    iokit.IOServiceGetMatchingService.restype = c_uint32
    iokit.IOServiceGetMatchingService.argtypes = [c_uint32, c_void_p]
    service = iokit.IOServiceGetMatchingService(0, match)
    if not service:
        return None
    iokit.IOCreatePlugInInterfaceForService.restype = c_int32
    iokit.IOCreatePlugInInterfaceForService.argtypes = [
        c_uint32,
        c_void_p,
        c_void_p,
        POINTER(c_void_p),
        POINTER(c_int32),
    ]
    plugin = c_void_p()
    score = c_int32()
    err = iokit.IOCreatePlugInInterfaceForService(
        service,
        _uuid(bytes([0x9D, 0xC7, 0xB7, 0x80, 0x9E, 0xC0, 0x11, 0xD4, 0xA5, 0x4F, 0x00, 0x0A, 0x27, 0x05, 0x28, 0x61])),
        _uuid(bytes([0xC2, 0x44, 0xE8, 0x58, 0x10, 0x9C, 0x11, 0xD4, 0x91, 0xD4, 0x00, 0x50, 0xE4, 0xC6, 0x42, 0x6F])),
        byref(plugin),
        byref(score),
    )
    iokit.IOObjectRelease(service)
    if err or not plugin:
        raise OSError(f"could not open the Arducam USB interface: 0x{err & 0xFFFFFFFF:08x}")
    table = ctypes.cast(plugin, POINTER(c_void_p))[0]
    slots = ctypes.cast(table, POINTER(c_void_p))
    query = ctypes.CFUNCTYPE(c_int32, c_void_p, _UUIDBytes, POINTER(c_void_p))(slots[1])
    device = c_void_p()
    err = query(
        plugin,
        _uuid_bytes(
            _uuid(
                bytes([0xA3, 0x3C, 0xF0, 0x47, 0x4B, 0x5B, 0x48, 0xE2, 0xB5, 0x7D, 0x02, 0x07, 0xFC, 0xEA, 0xE1, 0x3B])
            )
        ),
        byref(device),
    )
    release_plugin = ctypes.CFUNCTYPE(c_uint32, c_void_p)(slots[3])
    release_plugin(plugin)
    if err or not device:
        raise OSError(f"could not query the Arducam USB device: 0x{err & 0xFFFFFFFF:08x}")
    dev_table = ctypes.cast(device, POINTER(c_void_p))[0]
    dev_slots = ctypes.cast(dev_table, POINTER(c_void_p))
    seize = ctypes.CFUNCTYPE(c_int32, c_void_p)(dev_slots[29])
    err = seize(device)
    if err:
        ctypes.CFUNCTYPE(c_uint32, c_void_p)(dev_slots[3])(device)
        raise OSError(f"could not claim the Arducam: 0x{err & 0xFFFFFFFF:08x}")
    return _Arducam(device)


def lock_for_learning() -> None:
    """Freeze the connected Arducam-B0578: no auto white balance, fixed exposure and gain.

    Does nothing when that camera is not plugged in. A failure is logged and swallowed so
    opening the camera still works.
    """
    try:
        device = _open()
    except OSError as exc:
        logger.warning("Arducam lock failed: %s", exc)
        return
    if device is None:
        return
    try:
        device.set_control(_WB_AUTO, _PU, 0, 1)
        device.set_control(_WB_TEMPERATURE, _PU, _WHITE_BALANCE_K, 2)
        device.set_control(_HUE_CONTROL, _PU, _HUE, 2)
        device.set_control(_SATURATION_CONTROL, _PU, _SATURATION, 2)
        device.set_control(_AE_MODE, _CT, _MANUAL_AE, 1)
        device.set_control(_EXPOSURE_ABS, _CT, _EXPOSURE, 4)
        device.set_control(_GAIN_CONTROL, _PU, _GAIN, 2)
    except OSError as exc:
        logger.warning("Arducam lock failed: %s", exc)
        return
    finally:
        device.close()
    logger.info(
        "Arducam locked: white balance %d K (auto off), exposure %.1f ms, gain %d",
        _WHITE_BALANCE_K,
        _EXPOSURE / 10,
        _GAIN,
    )
