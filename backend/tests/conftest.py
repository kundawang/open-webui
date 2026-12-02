import os

# Importing open_webui.config requires a secret key; set it before any app import.
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-0123456789abcdef')

# The verification suite talks to a mock decisions server on 127.0.0.1. The host
# shell exports an HTTP proxy with a wildcard no_proxy that some HTTP stacks do
# not match, so pin loopback bypass for the test process.
os.environ['NO_PROXY'] = '127.0.0.1,localhost'
os.environ['no_proxy'] = '127.0.0.1,localhost'
