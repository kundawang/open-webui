import os

# Importing open_webui.config requires a secret key; set it before any app import.
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-0123456789abcdef')
