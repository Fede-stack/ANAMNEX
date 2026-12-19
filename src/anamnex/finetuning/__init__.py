from .. import evaluation as _evaluation  # registers clinical_sim
from .._compat import alias

from . import capture_doctor
alias("capture_doctor", capture_doctor)
from . import build_doctor_dataset
alias("build_doctor_dataset", build_doctor_dataset)

from .pipeline import build_dataset, collect, enable_capture, train, use_in_arena

__all__ = ["collect", "enable_capture", "build_dataset", "train", "use_in_arena",
           "capture_doctor", "build_doctor_dataset"]
