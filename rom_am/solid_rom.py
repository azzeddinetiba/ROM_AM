"""Old name of ``rom_am.static_surrogate``, to be removed after December 2027."""
from rom_am._deprecated_names import _DeprecatedNames, _translate
from rom_am.static_surrogate import StaticSurrogate


class solid_ROM(_DeprecatedNames, StaticSurrogate):
    """Deprecated: use ``rom_am.static_surrogate.StaticSurrogate``."""

    _replacement = "rom_am.static_surrogate.StaticSurrogate"
    _renamed_arguments = {
        # train
        "pres_data": "input_data",
        "disp_data": "output_data",
        "previous_disp_data": "previous_output_data",
        "rank_pres": "rank_input",
        "rank_disp": "rank_output",
        "forcesReduc_model": "inputReduc_model",
        "dispReduc_model": "outputReduc_model",
        "trained_forcesReduc": "trained_inputReduc",
        "trained_dispReduc": "trained_outputReduc",
        # predict
        "new_pres": "new_input",
        "previous_disp": "previous_output",
        # reduce_input
        "new_load": "new_input",
    }
    _renamed_attributes = {
        "forcesReduc": "inputReduc",
        "dispReduc_model": "outputReduc_model",
        "stored_load_coeffs": "stored_input_coeffs",
        "stored_disp_coeffs": "stored_output_coeffs",
        "current_disp_coeff": "current_output_coeff",
        "predLoadCoeffs": "predInputCoeffs",
        "predDispCoeffs": "predOutputCoeffs",
        **{f"{old}_coeff_{name}": f"{new}_coeff_{name}"
           for old, new in (("pres", "input"), ("disp", "output"))
           for name in ("max", "min", "max_min", "mean", "nrm", "std")},
    }

    def train(self, *args, **kwargs):
        return super().train(*args, **_translate(kwargs, self._renamed_arguments))

    def pred(self, *args, **kwargs):
        return super().predict(*args, **_translate(kwargs, self._renamed_arguments))

    def reduce_load(self, *args, **kwargs):
        return super().reduce_input(*args, **_translate(kwargs, self._renamed_arguments))

    def return_big_disps(self):
        return super().return_big_outputs()

    def return_big_strains(self):
        return super().predict_stored_inputs()
