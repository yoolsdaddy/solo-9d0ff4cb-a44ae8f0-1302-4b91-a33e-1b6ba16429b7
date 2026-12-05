"""Create the Flask app for gunicorn (``gunicorn app.wsgi:app``)."""

from .app import app

__all__ = ["app"]
