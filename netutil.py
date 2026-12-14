"""wellness/netutil.py - web requests that work on a Mac where Python has no certificate store."""
import ssl
import urllib.request


def ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def open_url(url: str, timeout: float = 8.0):
    req = urllib.request.Request(url, headers={"User-Agent": "wellness-coach/1.0"})
    return urllib.request.urlopen(req, timeout=timeout, context=ssl_context())
