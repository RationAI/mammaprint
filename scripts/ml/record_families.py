"""Normalize the project accession keys without importing an analysis worker."""

import re


def record_family(record):
    return re.sub(r"-\d+$", "", record)


def canonical_family(record):
    family = record_family(record)
    year, delimiter, number = family.partition("/")
    return (
        f"{int(year)}/{int(number)}"
        if delimiter and year.isdigit() and number.isdigit()
        else family
    )
