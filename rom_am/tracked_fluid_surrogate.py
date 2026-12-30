"""Old name of ``rom_am.tracked_param_dyn_surrogate``, to be removed after December 2027."""
from rom_am._deprecated_names import _DeprecatedNames, _translate
from rom_am.fluid_surrogate import _RENAMED_ARGUMENTS, _RENAMED_ATTRIBUTES
from rom_am.tracked_param_dyn_surrogate import TrackedParamDynSurrogate


class TrackedFluidSurrog(_DeprecatedNames, TrackedParamDynSurrogate):
    """Deprecated: use ``rom_am.tracked_param_dyn_surrogate.TrackedParamDynSurrogate``."""

    _replacement = "rom_am.tracked_param_dyn_surrogate.TrackedParamDynSurrogate"
    _renamed_arguments = _RENAMED_ARGUMENTS
    _renamed_attributes = _RENAMED_ATTRIBUTES

    def __setstate__(self, state):
        super().__setstate__(state)
        # Attributes that the models saved by v0.3.x may not have
        self.__dict__.setdefault("aligned_high_accuracy", False)
        self.__dict__.setdefault("rank_one_update_times", [])

    def train(self, *args, **kwargs):
        return super().train(*args, **_translate(kwargs, self._renamed_arguments))

    def augmentData(self, *args, **kwargs):
        return super().augmentData(*args, **_translate(kwargs, self._renamed_arguments))

    def predict(self, *args, **kwargs):
        return super().predict(*args, **_translate(kwargs, self._renamed_arguments))

    # augmentData calls the new name: it goes through the old one, that subclasses may override
    def _updateStateBasis(self, *args, **kwargs):
        return self._updateLoadBasis(*args, **kwargs)

    def _updateLoadBasis(self, *args, **kwargs):
        return super()._updateStateBasis(*args, **_translate(kwargs, self._renamed_arguments))
