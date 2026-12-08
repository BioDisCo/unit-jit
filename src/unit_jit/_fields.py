"""Borrow object fields while a unit-stripped body executes."""

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class _SavedField:
    fields: dict[str, Any]
    name: str
    original: Any
    prepared: Any
    base_unit: Any

    def restored_value(self, current):
        if current is self.prepared or current is self.original:
            return self.original
        if self.base_unit is None:
            # Container field rebinding is excluded by inference.
            return self.original
        return self.original._REGISTRY.Quantity(current, self.base_unit)

    def restore(self):
        self.fields[self.name] = self.restored_value(self.fields[self.name])


class FieldJournal:
    def __init__(self):
        self.entries: list[_SavedField] = []

    def install(self, fields, name, prepared, base_unit=None):
        self.entries.append(_SavedField(fields, name, fields[name], prepared, base_unit))
        fields[name] = prepared

    def restore(self):
        """Continue unwinding if one field's backend constructor raises."""
        errors: list[Exception] = []
        for field in reversed(self.entries):
            try:
                field.restore()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup("failed to restore JIT argument fields", errors)
