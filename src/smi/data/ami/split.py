"""
Team-level split of AMI for task D: the official AMI full-corpus partition, by meeting series.

Source: https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml , "Full-corpus partition of meetings" (the partition
AMI defines for its content-abstraction tasks, which include summarisation). A scenario series (e.g. ES2002) is one
team of four, so splitting by series keeps every team wholly on one side.

    analysis  = SA, the training part of the seen data   -> the only data task D analyses
    held_out  = SB (dev) + SC (unseen evaluation data)    -> never analysed, kept unseen for later design checks
    excluded  = IB4005: in no set ("it has speakers in common with two sets of data")
"""

from __future__ import annotations

from smi.data.ami.acts import series_of

SOURCE = "https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml#Full-corpus partition of meetings"

SA_TRAIN = (
    "ES2002", "ES2005", "ES2006", "ES2007", "ES2008", "ES2009", "ES2010", "ES2012", "ES2013", "ES2015", "ES2016",
    "IS1000", "IS1001", "IS1002", "IS1003", "IS1004", "IS1005", "IS1006", "IS1007",
    "TS3005", "TS3008", "TS3009", "TS3010", "TS3011", "TS3012",
    "EN2001", "EN2003", "EN2004", "EN2005", "EN2006", "EN2009",
    "IN1001", "IN1002", "IN1005", "IN1007", "IN1008", "IN1009", "IN1012", "IN1013", "IN1014", "IN1016",
)
SB_DEV = ("ES2003", "ES2011", "IS1008", "TS3004", "TS3006", "IB4001", "IB4002", "IB4003", "IB4004", "IB4010", "IB4011")
SC_EVAL = ("ES2004", "ES2014", "IS1009", "TS3003", "TS3007", "EN2002")
EXCLUDED = ("IB4005",)


def split_of_series(series: str) -> str:
    """'analysis', 'held_out' or 'excluded'. A series in none of the lists raises, so a new one is never guessed."""
    if series in SA_TRAIN:
        return "analysis"
    if series in SB_DEV or series in SC_EVAL:
        return "held_out"
    if series in EXCLUDED:
        return "excluded"
    raise KeyError(f"series {series!r} is not in the AMI full-corpus partition")


def split_of_meeting(meeting: str) -> str:
    return split_of_series(series_of(meeting))
