from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from spektrafilm.utils import io as io_module


class FailingOutput:
    def __init__(self, fail_at, *, cleanup_error=False):
        self.fail_at = fail_at
        self.cleanup_error = cleanup_error
        self.calls = []
        self.error = ''

    def open(self, filename, spec):
        self.calls.append('open')
        self.error = 'backend open diagnostic'
        return self.fail_at != 'open'

    def write_image(self, pixels):
        self.calls.append('write')
        self.error = 'backend write diagnostic'
        return self.fail_at != 'write'

    def close(self):
        self.calls.append('close')
        self.error = 'backend close diagnostic'
        if self.cleanup_error:
            raise RuntimeError('cleanup exception')
        return self.fail_at != 'close'

    def geterror(self):
        return self.error


@pytest.mark.unit
@pytest.mark.parametrize('operation', ['open', 'write', 'close'])
def test_save_reports_backend_failure_and_always_closes(monkeypatch, operation):
    output = FailingOutput(operation)
    monkeypatch.setattr(io_module.oiio.ImageOutput, 'create', lambda filename: output)
    with pytest.raises(OSError, match=rf'{operation}.*output.png.*backend {operation} diagnostic'):
        io_module.save_image_oiio('output.png', np.full((2, 2, 3), 0.5))
    assert output.calls == (['open', 'close'] if operation == 'open' else ['open', 'write', 'close'])


@pytest.mark.unit
@pytest.mark.parametrize('cleanup_exception', [False, True])
def test_save_preserves_primary_failure_when_cleanup_also_fails(monkeypatch, cleanup_exception):
    output = FailingOutput('write', cleanup_error=cleanup_exception)
    original_close = output.close

    def failing_close():
        original_close()
        return False

    monkeypatch.setattr(output, 'close', failing_close)
    monkeypatch.setattr(io_module.oiio.ImageOutput, 'create', lambda filename: output)
    with pytest.raises(OSError, match='write.*backend write diagnostic') as caught:
        io_module.save_image_oiio('output.png', np.full((2, 2, 3), 0.5))
    assert output.calls.count('close') == 1
    assert 'clos' in caught.value.__notes__[0]


@pytest.mark.unit
def test_save_reports_create_failure_diagnostic(monkeypatch):
    monkeypatch.setattr(io_module.oiio.ImageOutput, 'create', lambda filename: None)
    monkeypatch.setattr(io_module.oiio, 'geterror', lambda: 'no output plugin')
    with pytest.raises(OSError, match='output.png.*no output plugin'):
        io_module.save_image_oiio('output.png', np.full((2, 2, 3), 0.5))


@pytest.mark.integration
def test_save_to_missing_parent_reports_real_open_failure(tmp_path):
    destination = tmp_path / 'missing' / 'output.png'
    # Isolate native plugins: writing after a failed open can crash the process.
    script = '''
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from spektrafilm.utils.io import save_image_oiio
try:
    save_image_oiio(sys.argv[2], np.full((2, 2, 3), 0.5))
except OSError as error:
    assert 'open' in str(error) and 'output.png' in str(error)
else:
    raise AssertionError('save unexpectedly succeeded')
'''
    result = subprocess.run(
        [sys.executable, '-c', script, str(Path(io_module.__file__).parents[2]), str(destination)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.integration
@pytest.mark.parametrize('extension,bit_depth,tolerance', [
    ('png', 8, 1 / 255),
    ('jpg', 8, 0.01),
    ('tif', 8, 1 / 255),
    ('tif', 16, 1 / 65535),
    ('tif', 32, 1e-7),
    ('exr', 16, 1e-3),
    ('exr', 32, 1e-7),
])
def test_save_real_format_pixels_roundtrip(tmp_path, extension, bit_depth, tolerance):
    destination = tmp_path / f'output.{extension}'
    image = np.full((4, 4, 3), 0.25)
    io_module.save_image_oiio(str(destination), image, bit_depth=bit_depth)
    actual = io_module.load_image_oiio(str(destination))
    np.testing.assert_allclose(actual, image, rtol=0, atol=tolerance)
