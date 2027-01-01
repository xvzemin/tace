from collections.abc import Mapping
from numbers import Integral
from typing import TypeVar

T = TypeVar("T")


def atomic_number(element: int | str) -> int:
    """Resolve an atomic number or a case-sensitive chemical symbol.

    Parameters
    ----------
    element : int or str
        Atomic number (including a decimal string) or standard symbol.

    Returns
    -------
    int
        Atomic number, not a zero-based element index.

    Examples
    --------
    >>> from equivariantx.utils import atomic_number
    >>> atomic_number("He")
    2
    """
    if isinstance(element, str):
        if element.isdecimal():
            number = int(element)
        else:
            from ase.data import atomic_numbers

            number = atomic_numbers.get(element, 0)
    elif isinstance(element, Integral) and not isinstance(element, bool):
        number = int(element)
    else:
        number = 0
    if not 1 <= number <= 118:
        raise ValueError(
            f"Unknown chemical element: {element!r}. Use a symbol such as He or an atomic number from 1 to 118."
        )
    return number


def element_mapping(values: Mapping[int | str, T]) -> dict[int, T]:
    """Normalize element keys before building an element-indexed table.

    Parameters
    ----------
    values : mapping
        One entry per specified element, keyed by symbol or atomic number.

    Returns
    -------
    dict
        Values keyed by atomic number. Duplicate elements are rejected.

    Examples
    --------
    >>> from equivariantx.utils import element_mapping
    >>> element_mapping({"He": 0.4, "O": 1.0})
    {2: 0.4, 8: 1.0}
    """
    result = {}
    for key, value in values.items():
        number = atomic_number(key)
        if number in result:
            raise ValueError(f"Duplicate element {key!r} (Z={number}).")
        result[number] = value
    return result
