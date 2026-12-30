#!/usr/bin/env python3
"""
View and edit *.PS2_VEH_MAIN files (field names taken from SCES_555.73).

  python veh_tool.py show CAR                  every named field
  python veh_tool.py all  CAR                  every 4-byte word in the file
  python veh_tool.py tune CAR NEW Engine.EnginePower=2 @0x1234=5
  python veh_tool.py find CAR 1400
  python veh_tool.py compare CAR_A CAR_B       named fields that differ

Bikes, snowcats and snowmobiles have extra fields: add --type bike,
--type snowcat or --type snowmobile. Those are untested.
"""
import argparse
import math
import struct
import sys
from pathlib import Path

FIELDS = {}   # name -> (base, offset, kind)
TWINS = {}    # name -> offset of the copy for the other wheel of the axle
TYPES = {}    # name -> vehicle type it belongs to


def add(group, names, start, step=4, base="P", kind="f", vtype=None):
    for i, name in enumerate(names.split()):
        key = f"{group}.{name}"
        FIELDS[key] = (base, start + i * step, kind)
        if vtype:
            TYPES[key] = vtype


def at(group, base="P", kind="f", vtype=None, **fields):
    for name, offset in fields.items():
        add(group, name, offset, base=base, kind=kind, vtype=vtype)


# Bases: P = block pointed to by 0x20, C = block pointed to by 0x24, F = file
for axle, shift in (("Front", 0), ("Back", 0x2E0)):
    for group, fields in (
        ("Suspensions", dict(SpringK=0x2E8, SpringDamping=0x2EC,
                             SpringDampingRebound=0x2F0, LoadedLen=0x2E4)),
        ("Wheels", dict(Radius=0x270, GrooveWidth=0x274,
                        SidewaysFricCoeff=0x258, ForwardsFricCoeff=0x25C,
                        TractionControl=0x260, LateralFrictionClip=0x264,
                        TractionControlFadeInStartSpeed=0x268,
                        TractionControlFadeInEndSpeed=0x26C)),
    ):
        for name, offset in fields.items():
            key = f"{group}_{axle}.{name}"
            FIELDS[key] = ("P", offset + shift, "f")
            TWINS[key] = offset + shift + 0x170

at("CM", CMLocalStableY=0x144, CMLocalStableZ=0x148,
   CMLocalCrashY=0x154, CMLocalCrashZ=0x158)
add("Inertia_Matrix", "BoxSizeX BoxSizeY BoxSizeZ", 0x50)
at("Chassis", Mass=0x164, InverseMass=0x168)          # found from the data
at("Steering", MaxSteerAngle=0x80C, InterpolationRate=0x810, kind="rad")
at("Steering", YawAssistAntiSpinAngle1=0x7E8, YawAssistAntiSpinAngle2=0x7EC,
   kind="cos")
at("Steering", SteerReductionHalfSpeed=0x7D0, AlignForwards=0x7D4,
   YawAssistSteeringScale=0x7D8, YawAssist=0x7DC, YawAssistSpeedStart=0x7E0,
   YawAssistSpeedEnd=0x7E4, AngVelSteeringScalar=0x814,
   AngVelSteerEffectScalar=0x818, YawAssistAntiSpinSteeringScale=0x7F0,
   YawAssistAntiSpin=0x7F4)
at("Engine", EnginePower=0x790, PowerToFrontWheels=0x794,
   ReversePowerModifier=0x798, ThrottleUpTime=0x7AC, FrictionFadeIn=0x7B0)
add("Engine", " ".join(f"SpeedBandValue{i:02d}" for i in range(11)), 0x7B4,
    step=1, kind="byte")
at("Chassis", AirDragScale=0x820, AirDragScaleJumping=0x824,
   RollTorqueScale=0x828, PitchTorqueScale=0x82C, CameraShakeThreshold=0x830,
   CameraShakeScale=0x834, SpringTorqueScale=0x838, DetachWheelTweak=0x848,
   GroovePosTweakXFront=0x84C, GroovePosTweakXBack=0x850)
at("Chassis", FallOffPitchAngle=0x83C, FallOffRollAngle=0x840, kind="rad")
add("Brakes", "HandBrakeFactor BrakeFactor BrakeScale_Front BrakeScale_Back",
    0x7C0)
add("FlightControl", "YawDamping YawTorque PitchDamping PitchTorque "
    "RollDamping RollTorque AlignTorque ExtraG FlightCtrlLevel "
    "FlightDampLevel FlightCrashThreshold", 0x85C)
add("Boost", "FullHeatTime FullCoolTime ColdSurfaceCoolDownModifier "
    "CriticalTime AccelBoost CornerBoost", 0x89C)
add("Boost", "UprightBoost UprightDamping", 0x8BC)
at("Boost", ReductionSpeed=0x8C4, EnhanceSpeed=0x8CC, kind="mph")
at("Boost", ReductionFactor=0x8C8, EnhanceFactor=0x8D0)
add("TractionControl", "Level MinSlip MaxSlip", 0x770)
add("ContactPointShift", "ShiftZFrontOffset ShiftZBackOffset "
    "ShiftXFrontOffset ShiftXBackOffset WeightTransferBackOnSteer", 0x900)
add("BobSleighEffects", "AirResistanceModifier YawAssistScale YawDamping "
    "FrictionModifier VelFadeInStart VelFadeInEnd BoostEnhanceFactor", 0x924)
at("BobSleighEffects", BoostTopSpeedCap=0x940, kind="mph")
add("Multiplayer_Modifiers", "ScaleBoxX ScaleBoxY ScaleBoxZ", 0x950)
# 16 surface types, 36 bytes each. The game code gives no surface names.
for i in range(16):
    base = 0x960 + i * 36
    group = f"VehicleSurfaceHandling{i:02d}"
    add(group, "SidewaysFrictionCoeff ForwardsFrictionCoeff ViscosityCoeff "
        "RollingResistanceCoeff SurfaceBumpynessModifier SinkValue "
        "ForceTractionControl", base)
    at(group, CoolDownContinueTime=base + 32)
add("VehicleBoostExplosion", "LifeTime ExpansionRate MaxRadius MaxDamage "
    "MaxForce", 0x4A0, base="F")
at("VehicleCommon", base="C", Toughness=4, CollisionAggression=12)
add("BikeHandling", "KeepUpRightTorqueScale KeepUpRightDampingScale "
    "YawSpeedPower YawDesiredRateScale YawDesiredRateMax YawTorqueScale "
    "SteerRate RollDamping RollScale SidewaysFrictionModiferOnHandBrake "
    "SidewaysFrictionModiferOnWheelSpin "
    "SidewaysFrictionModiferWheelSpinRangeStart "
    "SidewaysFrictionModiferWheelSpinRangeEnd "
    "SidewaysFrictionModiferOverall LowSpeedTurningTigthness "
    "LowSpeedTurningTigthnessOnAcceleration WheelSpinOversteerValueRangeStart "
    "WheelSpinOversteerValueRangeEnd WheelSpinOversteerSeverity",
    0xCEC, vtype="bike")
add("SnowCatHandling", "SpeedNormalSteeringFadeInStart "
    "SpeedNormalSteeringFadeInEnd SnowCatYawAssistSteeringScale "
    "SnowCatYawAssistSteering", 0xCE0, vtype="snowcat")
at("Skidoo_Leaning", vtype="snowmobile", MaxLeanAngle=0xCEC, LeanTorque=0xCF0)
at("Skidoo_SideSkidding", vtype="snowmobile", MaxSkidAngle=0xCFC,
   SideSkidTorque=0xD00, SidewaysVelScrubOff=0xD04)
# Not named in the game code: identified from the data
add("CentreOfMass", "X Y Z", 0x40)
for wheel in range(4):
    add(f"WheelPosition{wheel}", "X Y Z", 0x1B0 + wheel * 0x170)


def u32(data, offset):
    return struct.unpack_from("<I", data, offset)[0]


def position(data, name):
    base, offset, _ = FIELDS[name]
    pointer = {"P": 0x20, "C": 0x24}.get(base)
    return offset + (u32(data, pointer) if pointer else 0)


def read(data, name):
    """Value in display units, or None if this file does not store it."""
    at_, kind = position(data, name), FIELDS[name][2]
    size = 1 if kind == "byte" else 4
    if at_ + size > len(data) or data[at_:at_ + size] == b"\xbc" * size:
        return None
    if kind == "byte":
        return data[at_]
    x = struct.unpack_from("<f", data, at_)[0]
    if kind == "rad":
        return math.degrees(x)
    if kind == "cos":
        return math.degrees(math.acos(max(-1.0, min(1.0, x))))
    return x * 2.236936 if kind == "mph" else x


def write(data, name, value):
    at_, kind = position(data, name), FIELDS[name][2]
    if read(data, name) is None:
        raise ValueError(f"{name} is not stored in this file")
    if not math.isfinite(value):
        raise ValueError("value must be a finite number")
    offsets = [at_]
    if name in TWINS:
        offsets.append(at_ + TWINS[name] - FIELDS[name][1])
    if kind == "byte":
        if not (value.is_integer() and 0 <= value <= 255):
            raise ValueError(f"{name} takes a whole number from 0 to 255")
        data[at_] = int(value)
        return
    if kind == "rad":
        value = math.radians(value)
    elif kind == "cos":
        value = math.cos(math.radians(value))
    elif kind == "mph":
        value /= 2.236936
    for offset in offsets:
        struct.pack_into("<f", data, offset, value)


def describe(word):
    """(type, text) for a word that has no name."""
    if word == b"\xbc" * 4:
        return "filler", ""
    number = struct.unpack("<f", word)[0]
    if word == bytes(4) or (math.isfinite(number) and 1e-5 <= abs(number) <= 1e7):
        return "float", f"{number:.9g}"
    return "int", str(struct.unpack("<i", word)[0])


def names_for(vtype):
    return [n for n in FIELDS if TYPES.get(n) in (None, vtype)]


def labels(data, vtype):
    found = {}
    for name in names_for(vtype):
        if read(data, name) is None:
            continue
        start = position(data, name)
        found.setdefault(start & ~3, []).append(name)
        if name in TWINS:
            twin = start + TWINS[name] - FIELDS[name][1]
            found.setdefault(twin, []).append(name + " (other wheel)")
    return found


def load(path):
    data = bytearray(Path(path).read_bytes())
    if len(data) < 0x500 or u32(data, 0x20) + 0xCE0 > len(data):
        raise ValueError(f"{path}: not a recognised vehicle file")
    return data


def main():
    ap = argparse.ArgumentParser(description="View and edit vehicle files")
    ap.add_argument("command", choices="show all tune find compare".split())
    ap.add_argument("car")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--type", choices=["bike", "snowcat", "snowmobile"])
    args = ap.parse_intermixed_args()
    data = load(args.car)

    if args.command == "show":
        for name in names_for(args.type):
            value = read(data, name)
            text = "not stored" if value is None else f"{value:.6g}"
            print(f"0x{position(data, name):05X}  {name:58} {text}")

    elif args.command == "all":
        known = labels(data, args.type)
        for offset in range(0, len(data), 4):
            word = bytes(data[offset:offset + 4])
            if len(word) < 4:
                print(f"0x{offset:05X}  {word.hex()}")
                break
            kind, text = describe(word)
            ascii_ = "".join(chr(c) if 32 <= c < 127 else "." for c in word)
            names = ", ".join(f"{n}={read(data, n.split(' ')[0]):.6g}"
                              for n in known.get(offset, []))
            print(f"0x{offset:05X}  {word.hex()}  {ascii_}  {kind:6} "
                  f"{text:>15}  {names}")

    elif args.command == "find":
        if len(args.args) != 1:
            ap.error("find CAR VALUE")
        wanted = float(args.args[0])
        known = labels(data, args.type)
        for name in names_for(args.type):
            value = read(data, name)
            if value is not None and math.isclose(value, wanted, rel_tol=1e-3):
                print(f"0x{position(data, name):05X}  {name}  {value:.6g}")
        for offset in range(0, len(data) - 3, 4):
            x = struct.unpack_from("<f", data, offset)[0]
            if offset not in known and math.isclose(x, wanted, rel_tol=1e-3):
                print(f"0x{offset:05X}  (no name)  {x:.6g}")

    elif args.command == "compare":
        if len(args.args) != 1:
            ap.error("compare CAR_A CAR_B")
        other = load(args.args[0])
        for name in names_for(args.type):
            a, b = read(data, name), read(other, name)
            if a != b:
                print(f"{name:58} {a!s:>22} {b!s:>22}")

    else:
        if len(args.args) < 2:
            ap.error("tune CAR NEW_CAR Name=value ...")
        out, changes = Path(args.args[0]), args.args[1:]
        # if out.exists() and out.samefile(args.car):
        #     raise ValueError("write to a new file and keep the original")
        for change in changes:
            name, _, text = change.partition("=")
            value = float(text)
            if name.startswith("@"):
                offset = int(name[1:], 16)
                if offset % 4 or not 0 <= offset <= len(data) - 4:
                    raise ValueError(f"bad offset {name}")
                struct.pack_into("<f", data, offset, value)
            elif name in names_for(args.type):
                write(data, name, value)
                if name == "Chassis.Mass":
                    if value <= 0:
                        raise ValueError("mass must be above zero")
                    write(data, "Chassis.InverseMass", 1 / value)
            else:
                raise ValueError(f"unknown field {name} (see 'show')")
            print(change)
        out.write_bytes(data)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        pass
    except (ValueError, OSError, struct.error) as e:
        sys.exit(f"error: {e}")
