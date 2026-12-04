import os

# Importing open_webui.env requires a non-empty WEBUI_SECRET_KEY when auth is
# enabled. Keep the value off the 44-char raw-Fernet shape so the OAuth session
# table derives a valid Fernet key via SHA-256 (see models/oauth_sessions.py).
# setdefault lets an externally provided test secret take precedence.
os.environ.setdefault('WEBUI_SECRET_KEY', 'uid453-gemini-tts-test-secret-not-a-fernet-key')
