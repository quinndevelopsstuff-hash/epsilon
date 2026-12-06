# Exactly one worker: the game's tick loop is a thread inside the worker and must run once.
import os

bind = f"{os.environ.get('HOST', '0.0.0.0')}:{os.environ.get('PORT', '8765')}"
workers = 1
worker_class = "gthread"
threads = 8
timeout = 60
graceful_timeout = 10
preload_app = False
accesslog = None  # the game page polls every second; access logs would be noise
errorlog = "-"
loglevel = "info"
