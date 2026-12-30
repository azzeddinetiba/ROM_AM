"""Old name of ``rom_am.dyn_surrogate``, to be removed after December 2027."""
from rom_am._deprecated_names import _DeprecatedNames, _translate
from rom_am.dyn_surrogate import DynSurrogate

# Shared with tracked_fluid_surrogate.py
_RENAMED_ARGUMENTS = {
    # train
    "dispData": "controlData",
    "fluidPrevData": "prevStateData",
    "fluidData": "stateData",
    "rank_pres": "rank_state",
    "rank_disp": "rank_control",
    "precomputedReducLoad": "precomputedReducState",
    # augmentData
    "newdispData": "newControlData",
    "newfluidPrevData": "newPrevStateData",
    "newfluidData": "newStateData",
    # predict
    "newDisp": "newControl",
    "newPrevLoad": "newPrevState",
    "takes_low_dimensional_disp": "takes_low_dimensional_control",
    # all
    "solidReduc": "controlReduc",
}

_RENAMED_ATTRIBUTES = {
    "reducLoad": "reducState",
    "reducLoadLocals": "reducStateLocals",
    "reducDisp": "reducControl",
    "reducedLoadData": "reducedStateData",
    "reducedPrevLoadData": "reducedPrevStateData",
    "reducedDispData": "reducedControlData",
    "_load_latent_dim": "_state_latent_dim",
    "_disp_latent_dim": "_control_latent_dim",
}


class FluidSurrog(_DeprecatedNames, DynSurrogate):
    """Deprecated: use ``rom_am.dyn_surrogate.DynSurrogate``."""

    _replacement = "rom_am.dyn_surrogate.DynSurrogate"
    _renamed_arguments = _RENAMED_ARGUMENTS
    _renamed_attributes = _RENAMED_ATTRIBUTES

    def train(self, *args, **kwargs):
        return super().train(*args, **_translate(kwargs, self._renamed_arguments))

    def augmentData(self, *args, **kwargs):
        return super().augmentData(*args, **_translate(kwargs, self._renamed_arguments))

    def predict(self, *args, **kwargs):
        return super().predict(*args, **_translate(kwargs, self._renamed_arguments))
