"""Support of the old surrogate names (``FluidSurrog``, ``TrackedFluidSurrog``, ``solid_ROM``).

To be deleted after ``REMOVAL``, with ``fluid_surrogate.py``, ``tracked_fluid_surrogate.py``,
``solid_rom.py`` and ``tests/test_deprecated_surrogates.py``.
"""
import warnings

REMOVAL = "December 2027"


def _translate(kwargs, renamed):
    """Give their new names to the keyword arguments, with ``renamed`` = {old name: new name}."""
    translated = {}
    for name, value in kwargs.items():
        new_name = renamed.get(name, name)
        if new_name != name and new_name in kwargs:
            raise TypeError(f"'{name}' is the old name of '{new_name}': give only '{new_name}'")
        translated[new_name] = value
    return translated


def _forward(new_name):
    return property(lambda self: getattr(self, new_name),
                    lambda self, value: setattr(self, new_name, value),
                    doc=f"Old name of ``{new_name}``.")


class _DeprecatedNames:
    """Mixin of the old classes, placed before the new class in their bases.

    The old classes define:

    - ``_replacement``: the full name of the new class.
    - ``_renamed_arguments``, ``_renamed_attributes``: {old name: new name}. The old attributes
      become properties that read and write the new ones.
    """

    _replacement = None
    _renamed_arguments = {}
    _renamed_attributes = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for old_name, new_name in cls.__dict__.get("_renamed_attributes", {}).items():
            setattr(cls, old_name, _forward(new_name))

    def __init__(self, *args, **kwargs):
        warnings.warn(self._deprecation_message(), FutureWarning, stacklevel=2)
        super().__init__(*args, **kwargs)

    def __setstate__(self, state):
        # Saved models may come from before the renaming, with the old attribute names
        warnings.warn(self._deprecation_message() + " To keep this saved model, set model.__class__ "
                      "to the new class and save it again.", FutureWarning, stacklevel=2)
        self.__dict__.update(_translate(state, self._renamed_attributes))

    @classmethod
    def _deprecation_message(cls):
        return (f"{cls.__name__} is deprecated and will be removed after {REMOVAL}. Use {cls._replacement}, "
                "with the new argument and attribute names (see 'Renamed surrogates' in the README).")
