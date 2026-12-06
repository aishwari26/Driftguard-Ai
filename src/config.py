from typing import List, Tuple

ANALOGUE_SENSORS: List[str] = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Motor_current",
    "Oil_temperature",
]

DIGITAL_SENSORS: List[str] = [
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
]

ALL_SENSORS: List[str] = ANALOGUE_SENSORS + DIGITAL_SENSORS

# Four documented air-leak failure periods in UCI MetroPT-3 (2020)
FAILURE_INTERVALS: List[Tuple[str, str, str]] = [
    ("Failure_1", "2020-04-18 00:00:00", "2020-04-18 23:59:00"),
    ("Failure_2", "2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    ("Failure_3", "2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    ("Failure_4", "2020-07-15 14:30:00", "2020-07-15 19:00:00"),
]

# Provisional baseline cutoff (prior to Failure_1)
PROVISIONAL_BASELINE_END = "2020-03-31 23:59:59"