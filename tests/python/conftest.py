import os

import pytest

from samcore import SAMScan

# testdata directory (tests/data under the repo root); overridable via env
_DATA_DIR = os.environ.get(
    "SAMCORE_TEST_DATA_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "data"))
H5_PATH = os.path.join(_DATA_DIR, "testdata.h5sam")
H5SAMD_PATH = os.path.join(_DATA_DIR, "testdata.h5samd")

needs_data = pytest.mark.skipif(not os.path.exists(H5_PATH),
                                reason="no SAM testdata")
needs_h5samd = pytest.mark.skipif(not os.path.exists(H5SAMD_PATH),
                                  reason="no h5samd testdata")


@pytest.fixture(scope="module")
def h5():
    """A handler loaded from the sample .h5sam test data."""
    return SAMScan(H5_PATH)
