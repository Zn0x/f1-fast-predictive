"""Script de diagnóstico para inspeccionar offsets exactos en la memoria compartida LMU_Data."""

from __future__ import annotations

import mmap
import struct

from src.tire_monitor import (
    LMU_MEM,
    LMU_MEM_SIZE,
    TELEM_NUM_VEHICLES_OFFSET,
    TELEM_VEHICLE_SIZE,
    TELEM_VEHICLES_OFFSET,
    VEHICLES_OFFSET,
    rF2ScoringInfo,
    rF2VehicleTelemetry,
)


def _cstr(b: bytes) -> str:
    return b.split(b"\x00", 1)[0].decode("utf-8", "ignore").strip()


def main() -> None:
    mm = mmap.mmap(-1, LMU_MEM_SIZE, tagname=LMU_MEM, access=mmap.ACCESS_READ)
    try:
        raw = mm.read(LMU_MEM_SIZE)
    finally:
        mm.close()

    print("=== 1. rF2ScoringInfo antes de VEHICLES_OFFSET (2192) ===")
    for needle in (b"Spa", b"Circuit", b"Francorchamps", b"Le Mans", b"Monza"):
        p = raw.find(needle, 0, VEHICLES_OFFSET)
        if p != -1:
            print(f"  Track needle {needle!r} @ {p}: {_cstr(raw[p:p+64])!r}")

    for off in (1636, 1640, 1644, 1648, 1652):
        si = rF2ScoringInfo.from_buffer_copy(raw[off : off + 548])
        print(
            f"  SI @ {off}: track={_cstr(si.mTrackName)!r} | sess={int(si.mSession)} | "
            f"numVeh={int(si.mNumVehicles)} | curET={si.mCurrentET:.1f} | endET={si.mEndET:.1f} | "
            f"maxLaps={int(si.mMaxLaps)}"
        )

    print("\n=== 2. rF2VehicleScoring con stride=584 desde 2192 ===")
    for idx in (0, 1, 2, 37):
        off = VEHICLES_OFFSET + idx * 584
        chunk = raw[off : off + 584]
        vid = struct.unpack_from("<i", chunk, 0)[0]
        drv = _cstr(chunk[4:36])
        car = _cstr(chunk[36:100])
        laps = struct.unpack_from("<h", chunk, 100)[0]
        print(f"  Veh[{idx:02d}] @ {off}: mID={vid} | laps={laps} | drv={drv!r} | car={car!r}")
        for cname in (b"Hyper", b"LMGT3", b"LMP2", b"HY", b"GT3"):
            cp = chunk.find(cname, 450)
            if cp != -1:
                print(f"    class {cname!r} @ +{cp}: {_cstr(chunk[cp:cp+32])!r}")
        if idx == 37:
            c0 = raw[VEHICLES_OFFSET : VEHICLES_OFFSET + 584]
            ones = [o for o in range(480, 584) if chunk[o] == 1 and c0[o] == 0]
            print(f"    offsets en [480..583] donde Veh[37]==1 y Veh[0]==0: {ones}")

    print("\n=== 3. rF2VehicleTelemetry desde 128468 ===")
    hdr = list(raw[TELEM_NUM_VEHICLES_OFFSET : TELEM_NUM_VEHICLES_OFFSET + 4])
    active_v, player_idx, has_player, _ = hdr
    print(f"  Header @ {TELEM_NUM_VEHICLES_OFFSET}: active={active_v}, playerIdx={player_idx}, hasPlayer={has_player}")

    for needle in (b"Porsche Penske", b"Team WRT"):
        p = raw.find(needle, TELEM_VEHICLES_OFFSET)
        if p != -1:
            print(f"  Telem needle {needle!r} @ {p} (delta desde 128468 = {p - TELEM_VEHICLES_OFFSET})")

    # Probar strides posibles de Telemetry (1888 vs 1884 vs 1892 vs 1904)
    p0 = raw.find(b"Porsche Penske", TELEM_VEHICLES_OFFSET)
    p1 = raw.find(b"Porsche Penske", p0 + 100) if p0 != -1 else -1
    if p0 != -1 and p1 != -1:
        print(f"  Distancia entre Porsche #5 y Porsche #6 en Telemetry = {p1 - p0} bytes")

    p_wrt = raw.find(b"Team WRT", TELEM_VEHICLES_OFFSET)
    if p_wrt != -1 and p0 != -1:
        print(f"  Distancia Porsche #5 -> Team WRT = {p_wrt - p0} bytes")

    # Leer telemetría en player_idx con TELEM_VEHICLE_SIZE actual (1888)
    t_off = TELEM_VEHICLES_OFFSET + player_idx * TELEM_VEHICLE_SIZE
    if t_off + TELEM_VEHICLE_SIZE <= len(raw):
        tv = rF2VehicleTelemetry.from_buffer_copy(raw[t_off : t_off + TELEM_VEHICLE_SIZE])
        temps = [round(tv.mWheel[i].mTemperature[1] - 273.15, 1) for i in range(4)]
        wears = [round(tv.mWheel[i].mWear * 100.0, 1) for i in range(4)]
        print(
            f"  Telem[{player_idx}] @ {t_off} (stride={TELEM_VEHICLE_SIZE}): mID={int(tv.mID)} | "
            f"car={_cstr(tv.mVehicleName)!r} | track={_cstr(tv.mTrackName)!r} | "
            f"fuel={tv.mFuel:.2f}L / {tv.mFuelCapacity:.1f}L | "
            f"comp={_cstr(tv.mFrontTireCompoundName)!r} | temps={temps} | wears={wears}"
        )


if __name__ == "__main__":
    main()
