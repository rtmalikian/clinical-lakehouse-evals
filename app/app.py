"""Pipeline dashboard app (Databricks Apps pattern).

A dependency-light WSGI app that serves the dashboard built from the
lakehouse tables. On Databricks this file plus ``app.yaml`` is the Apps
deployment unit; locally it runs under any WSGI server or the stdlib
fallback in ``__main__``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_lakehouse.config import LakehouseConfig
from clinical_lakehouse.dashboard import build_dashboard_data, render_html
from clinical_lakehouse.lakehouse import get_layer


def application(environ, start_response):
    config = LakehouseConfig(root=Path(os.environ.get("LAKEHOUSE_ROOT", "lakehouse")))
    layer = get_layer(os.environ.get("LAKEHOUSE_ENGINE", "auto"))
    try:
        html = render_html(build_dashboard_data(config, layer))
        status = "200 OK"
    except Exception as exc:  # surface the error instead of a blank page
        html = f"<h1>Dashboard unavailable</h1><p>{exc}</p>"
        status = "500 Internal Server Error"
    body = html.encode()
    start_response(status, [("Content-Type", "text/html; charset=utf-8"),
                            ("Content-Length", str(len(body)))])
    return [body]


if __name__ == "__main__":
    from wsgiref.simple_server import make_server

    port = int(os.environ.get("PORT", "8000"))
    print(f"Serving dashboard on http://127.0.0.1:{port}")
    make_server("127.0.0.1", port, application).serve_forever()
