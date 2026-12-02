import os
import tempfile

# Must be set before any open_webui module is imported.
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-for-builtin-tool-tests')
os.environ.setdefault('DATA_DIR', tempfile.mkdtemp(prefix='owui-test-data-'))
