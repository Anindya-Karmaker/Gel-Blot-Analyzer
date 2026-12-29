"""Gel Blot Analyzer — AI control bridge (MCP).

Lets any MCP-capable AI client (Claude Desktop / Claude Code, LM Studio, Cursor, Ollama-based
clients, ...) operate the running app, LIVE, in the user's window.

How it fits together
--------------------
* A small HTTP server on 127.0.0.1 (token-protected) speaks MCP "Streamable HTTP" at /mcp
  (JSON responses, no SSE). Clients that support HTTP MCP can connect to it directly.
* gba_mcp_server.py is a zero-dependency stdio MCP server for clients that launch a command;
  it relays to this endpoint (and can start the app if it isn't running).
* The HTTP thread NEVER touches Qt. Every tool runs on the GUI thread through a queued signal
  (_Dispatcher). Actions that open a modal dialog (exec()) keep running inside the dialog's
  nested event loop; the worker notices the new dialog and returns status="dialog_open" so the
  AI can answer it — the same way a person would.
* Live preview: a purple AI cursor moves/ripples over the viewer for clicks and drags, every
  control the AI touches is revealed (tab switched, scrolled into view) and outlined before it
  changes, and the AI Control panel logs every call. The user can Pause or switch to View-only
  at any time; a configurable step delay slows the AI down so it can be followed.

Rules this module follows (see the project memory notes):
* No QLayout.itemAt() walks and no Python eventFilter (stale-wrapper segfault in PySide 6.10).
* paintEvent overrides never let an exception escape.
* Only one AI action runs at a time.
"""

import base64
import json
import math
import os
import re
import secrets
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from PySide6.QtCore import (QBuffer, QByteArray, QEvent, QIODevice, QObject, QPointF, QRectF,
                            Qt, QTimer, Signal)
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QGuiApplication, QImage, QKeyEvent,
                           QKeySequence, QMouseEvent, QPainter, QPen, QAction, QShortcut)
from PySide6.QtWidgets import (QAbstractButton, QAbstractSlider,
                               QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QDoubleSpinBox, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox,
                               QPlainTextEdit, QProgressDialog, QPushButton, QRadioButton, QScrollArea,
                               QScrollBar, QSpinBox, QStackedWidget, QTabBar, QTableView,
                               QTabWidget, QTextEdit, QVBoxLayout, QWidget,
                               QFileDialog, QMenu)

try:
    import shiboken6
    _is_valid = shiboken6.isValid
    _cpp_ptr = lambda o: shiboken6.getCppPointer(o)[0]
except Exception:  # pragma: no cover
    _is_valid = lambda o: o is not None
    _cpp_ptr = id

import numpy as np

import gba_mcp_schema as S
import gba_ai_gel as GEL

AI_COLOR = QColor("#7C3AED")          # violet: everything the AI draws on screen
OVERLAY_OBJECT_NAME = "GBA_AIOverlay"
PANEL_OBJECT_NAME = "GBA_AIControlPanel"


class ToolError(Exception):
    """A user-facing tool failure (returned to the AI as isError, never a crash)."""


# =============================================================================================
# Settings (port, token, preferences) — also read by gba_mcp_server.py
# =============================================================================================
_DEFAULTS = {
    "port": S.DEFAULT_PORT,
    "token": "",
    "enabled": False,              # OFF until the user turns it on in Settings
    "step_delay_ms": 250,
    "show_overlays": True,
    "permission": "full",          # "full" | "view"
    "tool_profile": "full",        # "full" (all tools) | "essential" (small local models)
}


def load_settings():
    data = dict(_DEFAULTS)
    try:
        with open(S.settings_path(), "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            data.update({k: raw[k] for k in raw if k in _DEFAULTS or k in ("active_port", "pid")})
            data["enabled"] = bool(raw.get("enabled", False))
    except Exception:
        pass
    if not data.get("token"):
        data["token"] = secrets.token_urlsafe(24)
        save_settings(data)
    return data


def _read_settings_file():
    try:
        with open(S.settings_path(), "r", encoding="utf-8") as f:
            raw = json.load(f)
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _merge_runtime_keys(data):
    """Return a copy of ``data`` whose active_port/pid never clobber ANOTHER live instance.

    Two app instances can overlap (the stdio relay launches a fresh copy while the user is
    quitting the old one). Each one keeps its own in-memory settings dict, so the old
    instance's stop() used to write back its stale copy — with active_port/pid popped —
    and erase the port the new instance had just recorded. The relay then polled a dead
    port forever ("did not become ready within 90s").

    Rule: the runtime keys are written only by the process they describe. If this process is
    not advertising itself (pid != os.getpid()), whatever another *live* process recorded on
    disk is preserved; a record left by a dead process (crash) or by this process is cleared.
    """
    out = dict(data)
    me = os.getpid()
    if out.get("pid") == me and out.get("active_port"):
        return out                                   # we are the running server: ours wins
    out.pop("active_port", None)
    out.pop("pid", None)
    disk = _read_settings_file()
    dpid, dport = disk.get("pid"), disk.get("active_port")
    if dport and dpid and dpid != me and S.pid_alive(dpid):
        out["active_port"] = dport
        out["pid"] = dpid
    return out


def save_settings(data):
    path = S.settings_path()
    try:
        data = _merge_runtime_keys(data)
    except Exception:
        pass
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        try:
            os.chmod(path, 0o600)       # the token is a credential for this machine's user
        except Exception:
            pass
    except Exception:
        pass


# =============================================================================================
# GUI-thread dispatcher
# =============================================================================================
class _Job:
    __slots__ = ("fn", "is_async", "event", "result", "error", "before_ids", "started",
                 "name", "jid", "finished_at", "reported")

    _seq = 0

    def __init__(self, fn, is_async=False, name=""):
        _Job._seq += 1
        self.jid = _Job._seq
        self.fn = fn
        self.is_async = is_async
        self.event = threading.Event()
        self.result = None
        self.error = None
        self.before_ids = set()
        self.started = False
        self.name = name
        self.finished_at = None
        self.reported = False

    def finish(self, value=None):
        if not self.event.is_set():
            self.result = value
            self.finished_at = time.time()
            self.event.set()

    def fail(self, err):
        if not self.event.is_set():
            self.error = err
            self.finished_at = time.time()
            self.event.set()


class _Dispatcher(QObject):
    submit = Signal(object)
    log = Signal(str, str)           # level, text
    activity = Signal(str)           # short "what the AI is doing" text for the status bar

    def __init__(self, bridge):
        super().__init__()
        self.bridge = bridge
        self.submit.connect(self._run, Qt.QueuedConnection)

    def _run(self, job):
        b = self.bridge
        job.started = True
        try:
            job.before_ids = set(b._window_ids_now())
        except Exception:
            job.before_ids = set()
        b.ai_depth += 1
        try:
            if job.is_async:
                job.fn(job)               # the fn calls job.finish()/job.fail() later
            else:
                job.finish(job.fn())
        except ToolError as e:
            job.fail(e)
        except Exception as e:  # noqa: BLE001 - report every failure to the AI
            job.fail(ToolError("%s: %s\n%s" % (type(e).__name__, e,
                                               "".join(traceback.format_exc(limit=6)))))
        finally:
            b.ai_depth -= 1


# =============================================================================================
# On-screen overlays (live preview)
# =============================================================================================
class _HighlightFrame(QWidget):
    """Violet outline drawn over the control the AI is about to use."""

    def __init__(self, target, caption=""):
        top = target.window()
        super().__init__(top)
        self.setObjectName(OVERLAY_OBJECT_NAME)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.caption = caption
        r = target.rect()
        tl = target.mapTo(top, r.topLeft())
        pad = 4
        cap_h = 18 if caption else 0
        self.setGeometry(tl.x() - pad, tl.y() - pad - cap_h, r.width() + 2 * pad,
                         r.height() + 2 * pad + cap_h)
        self._cap_h = cap_h
        self.raise_()
        self.show()
        QTimer.singleShot(1300, self._done)

    def _done(self):
        try:
            self.hide()
            self.deleteLater()
        except Exception:
            pass

    def paintEvent(self, _ev):
        try:
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing, True)
            pen = QPen(AI_COLOR, 3)
            p.setPen(pen)
            p.setBrush(QColor(124, 58, 237, 28))
            rect = QRectF(1.5, 1.5 + self._cap_h, self.width() - 3, self.height() - 3 - self._cap_h)
            p.drawRoundedRect(rect, 6, 6)
            if self.caption:
                f = QFont(self.font())
                f.setPointSizeF(max(8.0, f.pointSizeF() * 0.85))
                f.setBold(True)
                p.setFont(f)
                fm = QFontMetrics(f)
                w = min(self.width(), fm.horizontalAdvance(self.caption) + 12)
                p.setPen(Qt.NoPen)
                p.setBrush(AI_COLOR)
                p.drawRoundedRect(QRectF(0, 0, w, self._cap_h), 4, 4)
                p.setPen(Qt.white)
                p.drawText(QRectF(6, 0, w - 6, self._cap_h), Qt.AlignVCenter | Qt.AlignLeft,
                           self.caption)
            p.end()
        except Exception:
            pass


class _AiCursor(QWidget):
    """Violet pointer + click ripple drawn over the image viewer."""

    def __init__(self, viewer):
        super().__init__(viewer)
        self.setObjectName(OVERLAY_OBJECT_NAME)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.pos_ = None
        self.pressed = False
        self.ripple_t0 = None
        self.trail = []
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._fade)
        self._anim = QTimer(self)
        self._anim.setInterval(30)
        self._anim.timeout.connect(self.update)
        self.hide()

    def move_to(self, pt, pressed=False, ripple=False):
        try:
            parent = self.parentWidget()
            self.setGeometry(0, 0, parent.width(), parent.height())
            self.pos_ = QPointF(pt)
            self.pressed = pressed
            if pressed:
                self.trail.append(QPointF(pt))
                self.trail = self.trail[-400:]
            else:
                self.trail = []
            if ripple:
                self.ripple_t0 = time.time()
                self._anim.start()
            self.raise_()
            self.show()
            self.update()
            self._hide_timer.start(2200)
        except Exception:
            pass

    def _fade(self):
        self._anim.stop()
        self.trail = []
        self.hide()

    def paintEvent(self, _ev):
        try:
            if self.pos_ is None:
                return
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing, True)
            if len(self.trail) > 1:
                p.setPen(QPen(QColor(124, 58, 237, 120), 2, Qt.DashLine))
                for a, b in zip(self.trail, self.trail[1:]):
                    p.drawLine(a, b)
            if self.ripple_t0 is not None:
                t = time.time() - self.ripple_t0
                if t < 0.6:
                    r = 6 + 34 * t / 0.6
                    alpha = int(220 * (1 - t / 0.6))
                    p.setPen(QPen(QColor(124, 58, 237, alpha), 3))
                    p.setBrush(Qt.NoBrush)
                    p.drawEllipse(self.pos_, r, r)
                else:
                    self.ripple_t0 = None
                    self._anim.stop()
            x, y = self.pos_.x(), self.pos_.y()
            # arrow pointer with its tip on the point
            from PySide6.QtGui import QPolygonF
            poly = QPolygonF([QPointF(x, y), QPointF(x, y + 20), QPointF(x + 5, y + 15),
                              QPointF(x + 9, y + 24), QPointF(x + 12, y + 22),
                              QPointF(x + 8, y + 14), QPointF(x + 15, y + 14)])
            p.setPen(QPen(Qt.white, 1.5))
            p.setBrush(AI_COLOR if not self.pressed else QColor("#5B21B6"))
            p.drawPolygon(poly)
            f = QFont(self.font())
            f.setBold(True)
            f.setPointSizeF(max(7.5, f.pointSizeF() * 0.8))
            p.setFont(f)
            p.setPen(Qt.NoPen)
            p.setBrush(AI_COLOR)
            p.drawRoundedRect(QRectF(x + 14, y + 20, 22, 14), 3, 3)
            p.setPen(Qt.white)
            p.drawText(QRectF(x + 14, y + 20, 22, 14), Qt.AlignCenter, "AI")
            p.end()
        except Exception:
            pass


# =============================================================================================
# The bridge
# =============================================================================================
_IMAGE_EXT_FILTERS = {
    ".png": "PNG Files (*.png)", ".tif": "TIFF Files (*.tif *.tiff)",
    ".tiff": "TIFF Files (*.tif *.tiff)", ".jpg": "JPEG Files (*.jpg *.jpeg)",
    ".jpeg": "JPEG Files (*.jpg *.jpeg)", ".bmp": "BMP Files (*.bmp)",
    ".pptx": "Slide Files (*.pptx)",
}

_REGION_ANSWERS = [(r"hidden|visible", ["Show Markers", "Show", "Yes"])]

_INPUT_TYPES = (QAbstractButton, QAbstractSlider, QAbstractSpinBox, QComboBox, QLineEdit,
                QTextEdit, QPlainTextEdit, QTabWidget, QListWidget, QTableView, QGroupBox)


def _median3(x):
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return x
    return np.median(np.stack([np.r_[x[:1], x[:-1]], x, np.r_[x[1:], x[-1:]]]), axis=0)


class _Pilot(QObject):
    """Answers the app's own dialogs on behalf of a high-level AI tool (GUI thread).

    handlers: list of (match(widget) -> bool, handle(widget) -> None | "release").
    A matched top-level window is claimed once; its handler runs from a single-shot timer
    so a handler that opens a nested modal loop (wizard -> densitometry dialog) never
    blocks the polling. "release" hands the window back to the AI (it is then reported
    as dialog_open)."""

    def __init__(self, bridge, handlers, timeout_s=600):
        super().__init__(bridge.win)
        self.bridge = bridge
        self.handlers = list(handlers)
        self.claimed, self.released = set(), set()
        self.report, self.errors = {}, []
        self.t_end = time.time() + timeout_s
        self.timer = QTimer(self)
        self.timer.setInterval(120)
        self.timer.timeout.connect(self._tick)

    def start(self):
        self.bridge._pilots.append(self)
        self.timer.start()

    def stop(self):
        self.timer.stop()
        if self in self.bridge._pilots:
            self.bridge._pilots.remove(self)

    def owns(self, w):
        ptr = _cpp_ptr(w)
        if ptr in self.released:
            return False
        if ptr in self.claimed:
            return True
        for m, _ in self.handlers:
            try:
                if m(w):
                    return True
            except Exception:
                pass
        return False

    def _tick(self):
        if time.time() > self.t_end:
            self.stop()
            return
        for w in QApplication.topLevelWidgets():
            try:
                if not _is_valid(w) or not w.isVisible():
                    continue
                ptr = _cpp_ptr(w)
            except RuntimeError:
                continue
            if ptr in self.claimed or ptr in self.released:
                continue
            for m, fn in self.handlers:
                try:
                    hit = m(w)
                except Exception:
                    hit = False
                if hit:
                    self.claimed.add(ptr)
                    QTimer.singleShot(self.bridge.step_delay() + 200,
                                      lambda w=w, fn=fn, ptr=ptr: self._run(w, fn, ptr))
                    break

    def _run(self, w, fn, ptr):
        b = self.bridge
        b.ai_depth += 1
        try:
            if not _is_valid(w):
                return
            if fn(w) == "release":
                self.claimed.discard(ptr)
                self.released.add(ptr)
        except Exception as e:  # noqa: BLE001
            self.errors.append("%s: %s" % (type(e).__name__, e))
            b.dispatcher.log.emit("error", "   pilot: %s" % traceback.format_exc(limit=4))
        finally:
            b.ai_depth -= 1


class _ImageResult:
    def __init__(self, png, meta):
        self.png = png
        self.meta = meta


class AIBridge(QObject):
    LOCK_WAIT_S = 240.0                   # how long a 2nd state-changing call queues

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.settings = load_settings()
        self.ai_depth = 0
        self.paused = False
        self.server = None
        self.server_thread = None
        self.port = None
        self.last_client = ""
        self.file_answers = []            # queued answers for the next file chooser(s)
        self.file_dialog_requests = []    # choosers the AI triggered without an answer
        self._call_lock = threading.Lock()
        self._busy_with = None            # name of the state-changing tool now running
        self._busy_since = None
        self._inflight = {}               # jid -> _Job still running on the GUI thread
        self._bg_finished = []
        self._win_seq = 0
        self._ctl_seq = 0
        self._cursor = None
        self._pin = None
        self._pilots = []                 # active _Pilot objects (dialogs answered by smart tools)
        self._last_inspection = None
        self._preset_warning = None
        self._last_ladder_lanes = set()
        self.panel = None                  # AIActivityWindow (created on demand)
        self.settings_group = None
        self.settings_widgets = {}
        self.dispatcher = _Dispatcher(self)
        self.dispatcher.log.connect(self._on_log)
        self.dispatcher.activity.connect(self._on_activity)
        self._log_lines = []
        self._status_label = None
        self._patch_file_dialogs()

    # ----------------------------------------------------------------- server lifecycle
    def is_running(self):
        return self.server is not None

    def start(self):
        if self.server is not None:
            return True
        base = int(self.settings.get("port") or S.DEFAULT_PORT)
        last_err = None
        for port in range(base, base + S.PORT_TRIES):
            try:
                srv = ThreadingHTTPServer(("127.0.0.1", port), _make_handler(self))
                srv.daemon_threads = True
                self.server = srv
                self.port = port
                break
            except OSError as e:
                last_err = e
        if self.server is None:
            self._on_log("error", "Could not start AI control server: %s" % last_err)
            return False
        self.server_thread = threading.Thread(target=self.server.serve_forever,
                                              name="GBA-MCP-HTTP", daemon=True)
        self.server_thread.start()
        self.settings["active_port"] = self.port
        self.settings["pid"] = os.getpid()
        save_settings(self.settings)
        self._on_log("info", "AI control listening on %s" % self.endpoint_url())
        self._refresh_indicator()
        return True

    def stop(self):
        srv = self.server
        if srv is None:
            return
        self.server = None
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass
        self.settings.pop("active_port", None)
        self.settings.pop("pid", None)
        save_settings(self.settings)
        self._on_log("info", "AI control stopped.")
        self._refresh_indicator()

    def endpoint_url(self):
        return "http://127.0.0.1:%d/mcp" % (self.port or int(self.settings.get("port") or S.DEFAULT_PORT))

    def regenerate_token(self):
        self.settings["token"] = secrets.token_urlsafe(24)
        save_settings(self.settings)

    # ----------------------------------------------------------------- logging / indicator
    def _on_log(self, level, text):
        line = "%s  %s" % (time.strftime("%H:%M:%S"), text)
        self._log_lines.append((level, line))
        self._log_lines = self._log_lines[-800:]
        if self.panel is not None and _is_valid(self.panel):
            self.panel.append_log(level, line)
        if level == "info":
            self._refresh_indicator()

    def _on_activity(self, text):
        try:
            if self._status_label is not None and _is_valid(self._status_label):
                self._status_label.setText("● AI: " + text if text else self._idle_text())
        except Exception:
            pass

    def _idle_text(self):
        if not self.is_running():
            return ""
        if self.paused:
            return "● AI paused"
        return "● AI ready"

    def _refresh_indicator(self):
        try:
            if self._status_label is not None and _is_valid(self._status_label):
                t = self._idle_text()
                self._status_label.setText(t)
                self._status_label.setVisible(bool(t))
            if self.panel is not None and _is_valid(self.panel):
                self.panel.refresh()
            w = self.settings_widgets
            if w and _is_valid(w.get("status")):
                w["status"].setText(self.state_html())
                for key, val in (("enable", bool(self.settings.get("enabled"))), ("pause", self.paused)):
                    cb = w.get(key)
                    if cb is not None and _is_valid(cb) and cb.isChecked() != val:
                        cb.blockSignals(True)
                        cb.setChecked(val)
                        cb.blockSignals(False)
                for key in ("perm", "delay", "overlays", "pause"):
                    if w.get(key) is not None and _is_valid(w[key]):
                        w[key].setEnabled(bool(self.settings.get("enabled")))
        except Exception:
            pass

    # ----------------------------------------------------------------- user-side controls
    def state_html(self):
        if not self.settings.get("enabled"):
            return ("<span style='color:#9CA3AF'>●</span> Off — AI apps cannot connect. Tick the box "
                    "above to allow them.")
        if not self.is_running():
            return "<span style='color:#DC2626'>●</span> Enabled, but the server could not start (see Activity Log)."
        client = (" — last client: %s" % self.last_client) if self.last_client else ""
        paused = " — <b>PAUSED</b>" if self.paused else ""
        return ("<span style='color:#15803D'>●</span> On — listening on %s%s%s"
                % (self.endpoint_url(), paused, client))

    def set_enabled(self, on):
        self.settings["enabled"] = bool(on)
        save_settings(self.settings)
        if on:
            self.start()
        else:
            self.stop()
        self._refresh_indicator()

    def set_setting(self, key, value):
        self.settings[key] = value
        save_settings(self.settings)
        self._refresh_indicator()

    def set_paused(self, v):
        v = bool(v)
        if v == self.paused:
            return
        self.paused = v
        self._on_log("info", "AI control %s by the user." % ("PAUSED" if v else "resumed"))
        self._refresh_indicator()

    def show_settings(self):
        win = self.win
        try:
            win.open_settings_tab()
        except Exception:
            tw = getattr(win, "tab_widget", None)
            if tw is not None:
                tw.setCurrentIndex(tw.count() - 1)
        g = self.settings_group
        if g is not None and _is_valid(g):
            QTimer.singleShot(80, lambda: _is_valid(g) and self.reveal(g, "AI settings"))

    def show_activity(self):
        if self.panel is None or not _is_valid(self.panel):
            self.panel = AIActivityWindow(self)
        self.panel.refresh()
        self.panel.show()
        self.panel.raise_()
        self.panel.activateWindow()

    def _info(self, title, text):
        QMessageBox.information(self.win, title, text)

    def connect_client(self, name, path, found):
        if not found:
            QGuiApplication.clipboard().setText(json.dumps({"mcpServers": {S.SERVER_NAME: server_entry()}},
                                                           indent=2))
            self._info("Connect %s" % name,
                       "%s was not found on this computer.\n\nThe settings were copied to the "
                       "clipboard — paste them into its MCP configuration (mcpServers)." % name)
            return
        if _is_msix() and path.lower().startswith(os.environ.get("APPDATA", "~").lower()) \
                and not os.path.exists(path):
            QGuiApplication.clipboard().setText(json.dumps({"mcpServers": {S.SERVER_NAME: server_entry()}},
                                                           indent=2))
            self._info("Connect %s" % name,
                       "Open %s once and use its 'Edit Config' option so its settings file exists, "
                       "then click this button again.\n\n(The settings were also copied to the "
                       "clipboard.)" % name)
            return
        try:
            written = install_client_config(path)
        except ToolError as e:
            QMessageBox.warning(self.win, "Connect %s" % name, str(e))
            return
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self.win, "Connect %s" % name, "Could not update %s:\n%s" % (path, e))
            return
        self._on_log("info", "Added Gel Blot Analyzer to %s (%s)." % (name, written))
        extra = "" if self.settings.get("enabled") else (
            "\n\nAI control is still OFF — tick 'Allow AI assistants to control Gel Blot Analyzer' "
            "when you want the AI to connect.")
        if name == "LM Studio":
            # LM Studio loads mcp.json servers as plugins but enables them PER CHAT — without
            # this the model never receives the tools and claims it has no MCP access.
            extra += ("\n\nIn LM Studio, switch the tools on in each chat: click the plug "
                      "(Integrations) button next to the message box and enable "
                      "'mcp/gel-blot-analyzer'. Use a model with the Tool use badge.")
        self._info("Connect %s" % name,
                   "Gel Blot Analyzer was added to %s.\n\nRestart %s, then ask it something like "
                   '"Use Gel Blot Analyzer to show me the open image".%s' % (name, name, extra))

    def copy_claude_code(self):
        QGuiApplication.clipboard().setText(claude_code_command())
        self._info("Claude Code", "This command was copied to the clipboard — paste it into a "
                                  "terminal:\n\n" + claude_code_command())

    def show_other_clients(self):
        dlg = QDialog(self.win)
        # No stylesheet of its own: it follows the app's light/dark theme like every window.
        dlg.setObjectName(PANEL_OBJECT_NAME)
        dlg.setAttribute(Qt.WA_DeleteOnClose, True)
        dlg.setWindowTitle("Connect Ollama / other AI apps")
        dlg.resize(640, 520)
        lay = QVBoxLayout(dlg)
        txt = QPlainTextEdit(other_clients_text(self))
        txt.setReadOnly(True)
        f2 = QFont("Menlo" if sys.platform == "darwin" else "Consolas")
        f2.setStyleHint(QFont.Monospace)
        txt.setFont(f2)
        lay.addWidget(txt, 1)
        row = QHBoxLayout()
        cp = QPushButton("Copy All")
        cp.clicked.connect(lambda: QGuiApplication.clipboard().setText(txt.toPlainText()))
        row.addWidget(cp)
        row.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(dlg.close)
        row.addWidget(bb)
        lay.addLayout(row)
        dlg.show()

    def ask_regenerate_token(self):
        if QMessageBox.question(self.win, "New token",
                                "Generate a new token? Apps connected by URL (Claude Code over HTTP, "
                                "Open WebUI...) must be updated. One-click connections keep working."
                                ) == QMessageBox.Yes:
            self.regenerate_token()
            self._on_log("info", "New token generated.")

    # ----------------------------------------------------------------- file-dialog patch
    def _patch_file_dialogs(self):
        """Let the AI answer file choosers (which are native and otherwise unreachable).
        Only consulted when an answer is queued or when the chooser was opened by an
        AI-initiated action; the user's own clicks always get the real dialog."""
        if getattr(QFileDialog, "_gba_patched", False):
            QFileDialog._gba_bridge = self
            return
        QFileDialog._gba_bridge = self
        QFileDialog._gba_patched = True

        def make(name, orig):
            def patched(*a, **k):
                b = getattr(QFileDialog, "_gba_bridge", None)
                if b is not None and (b.file_answers or b.ai_depth > 0):
                    caption = k.get("caption", a[1] if len(a) > 1 else "")
                    if b.file_answers:
                        path, filt = b.file_answers.pop(0)
                        b.dispatcher.log.emit("info", "   file chooser '%s' answered: %s" % (caption, path))
                        if name == "getOpenFileNames":
                            return ([path], filt)
                        if name == "getExistingDirectory":
                            return path
                        return (path, filt)
                    b.file_dialog_requests.append(str(caption))
                    b.dispatcher.log.emit("warn", "   file chooser '%s' skipped (no answer_file_dialog)" % caption)
                    if name == "getOpenFileNames":
                        return ([], "")
                    if name == "getExistingDirectory":
                        return ""
                    return ("", "")
                return orig(*a, **k)
            return staticmethod(patched)

        for name in ("getOpenFileName", "getSaveFileName", "getOpenFileNames", "getExistingDirectory"):
            orig = getattr(QFileDialog, name)
            setattr(QFileDialog, name, make(name, orig))

    # ----------------------------------------------------------------- GUI execution
    def gui(self, fn, timeout=20.0):
        """Run fn() on the GUI thread and return its value (quick, read-only work)."""
        job = _Job(fn)
        self.dispatcher.submit.emit(job)
        if not job.event.wait(timeout):
            raise ToolError("The app is busy (timed out after %.0fs). Try again or call wait." % timeout)
        if job.error is not None:
            raise job.error
        return job.result

    def action(self, fn, name, timeout=30.0, is_async=False, auto_answers=None, auto_ok_info=False):
        """Run a state-changing action on the GUI thread, detecting dialogs it opens.

        auto_answers: list of (regex, [button texts]) — dialogs whose title/text match are
        answered automatically (e.g. an overwrite confirmation the caller already approved).
        """
        job = _Job(fn, is_async=is_async, name=name)
        self.dispatcher.submit.emit(job)
        t0 = time.time()
        answered = set()
        probe_pending = None
        if self.settings.get("auto_ok_info"):
            auto_ok_info = True
        while True:
            if job.event.wait(0.12):
                break
            if time.time() - t0 > timeout:
                self._inflight[job.jid] = job
                return {"status": "running", "job": job.jid,
                        "note": "Still working after %.0fs. Call wait to collect the result." % timeout}
            if not job.started:
                continue
            # Probe for dialogs this action opened (runs inside the dialog's event loop).
            if probe_pending is None or probe_pending.event.is_set():
                if probe_pending is not None and probe_pending.error is None:
                    dialogs = [d for d in (probe_pending.result or [])
                               if d["window_id"] not in job.before_ids and d["window_id"] not in answered]
                    if dialogs:
                        d = dialogs[0]
                        if auto_ok_info and d.get("kind") == "QMessageBox" and d.get("buttons") == ["OK"]:
                            auto_answers = list(auto_answers or []) + [(r"[\s\S]", ["OK"])]
                        hit = False
                        for rx, buttons in (auto_answers or []):
                            if re.search(rx, d.get("title", "") + "\n" + d.get("text", ""), re.I):
                                try:
                                    self.gui(lambda wid=d["window_id"], bt=buttons:
                                             self._press_dialog_button(wid, bt)[0].click(), timeout=5)
                                    answered.add(d["window_id"])
                                    self.dispatcher.log.emit("info", "   auto-answered '%s'" % d.get("title"))
                                    hit = True
                                except ToolError as e:
                                    self.dispatcher.log.emit("warn", "   auto-answer failed: %s"
                                                             % str(e).split("\n")[0])
                                break
                        if not hit:
                            self._inflight[job.jid] = job
                            return {"status": "dialog_open", "job": job.jid, "dialog": d,
                                    "note": "The action is waiting on this dialog. Answer it with "
                                            "respond_to_dialog / set_control / click_control "
                                            "(window_id=%s), then call wait or continue." % d["window_id"]}
                probe_pending = _Job(self._modal_probe)
                self.dispatcher.submit.emit(probe_pending)
        if job.error is not None:
            raise job.error
        out = {"status": "done"}
        if job.result is not None:
            out["result"] = job.result
        new_wins = self.gui(lambda: [w for w in self._windows_info()
                                     if w["window_id"] not in job.before_ids])
        if new_wins:
            out["new_windows"] = new_wins
        return out

    def _modal_probe(self):
        """Modal dialogs the AI must answer. Progress dialogs (they close by themselves) and
        dialogs a smart tool's _Pilot is answering are not reported."""
        out = []
        for w in self._top_windows():
            try:
                if w is self.win or isinstance(w, QProgressDialog):
                    continue
                if any(p.owns(w) for p in list(self._pilots)):
                    continue
                info = self._window_info(w)
            except RuntimeError:
                continue
            if info.get("modal"):
                out.append(info)
        return out

    def _collect_background(self):
        done = []
        for jid, job in list(self._inflight.items()):
            if job.event.is_set():
                self._inflight.pop(jid, None)
                rec = {"job": jid, "action": job.name}
                if job.error is not None:
                    rec["error"] = str(job.error).split("\n")[0]
                elif job.result is not None:
                    rec["result"] = job.result
                done.append(rec)
        return done

    def step_delay(self):
        try:
            return max(0, int(self.settings.get("step_delay_ms", 250)))
        except Exception:
            return 250

    def overlays_on(self):
        return bool(self.settings.get("show_overlays", True))

    # ----------------------------------------------------------------- windows & controls
    def _wid(self, w):
        if w is self.win:
            return "main"
        v = w.property("aiWinId")
        if not v:
            self._win_seq += 1
            v = "w%d" % self._win_seq
            w.setProperty("aiWinId", v)
        return str(v)

    def _top_windows(self):
        out = []
        for w in QApplication.topLevelWidgets():
            try:
                if not _is_valid(w) or not w.isVisible():
                    continue
                if w.objectName() in (PANEL_OBJECT_NAME, OVERLAY_OBJECT_NAME):
                    continue
                if isinstance(w, QMenu):
                    continue
                wt = w.windowType()
                if wt in (Qt.ToolTip, Qt.Popup, Qt.SplashScreen):
                    continue
                out.append(w)
            except RuntimeError:
                continue
        return out

    def _window_ids_now(self):
        return [self._wid(w) for w in self._top_windows()]

    def _windows_info(self):
        out = []
        for w in self._top_windows():
            out.append(self._window_info(w))
        return out

    def _window_info(self, w):
        modal = bool(w.isModal() or w.windowModality() != Qt.NonModal)
        info = {"window_id": self._wid(w), "title": w.windowTitle() or "",
                "kind": type(w).__name__, "modal": modal}
        if w is self.win:
            info["kind"] = "main window"
            info["modal"] = False
        if isinstance(w, QMessageBox):
            info["text"] = _plain(w.text())
            if w.informativeText():
                info["text"] += "\n" + _plain(w.informativeText())
            info["buttons"] = [_btn_text(b) for b in w.findChildren(QPushButton) if b.isVisibleTo(w)]
        elif isinstance(w, QDialog):
            texts = []
            for lab in w.findChildren(QLabel)[:6]:
                try:
                    t = _plain(lab.text())
                    if t and lab.isVisibleTo(w):
                        texts.append(t)
                except Exception:
                    pass
            if texts:
                info["text"] = "\n".join(texts)[:600]
            btns = []
            for bb in w.findChildren(QDialogButtonBox):
                btns += [_btn_text(b) for b in bb.buttons() if b.isVisibleTo(w)]
            if not btns:
                btns = [_btn_text(b) for b in w.findChildren(QPushButton)
                        if b.isVisibleTo(w) and b.text()][:12]
            info["buttons"] = btns
        return info

    def _window_by_id(self, wid):
        if not wid or wid == "main":
            return self.win
        for w in self._top_windows():
            if self._wid(w) == wid:
                return w
        raise ToolError("No open window with window_id '%s'. Call list_windows." % wid)

    def _front_dialog(self):
        dlgs = [w for w in self._top_windows() if w is not self.win]
        if not dlgs:
            raise ToolError("No dialog is open.")
        active = QApplication.activeModalWidget()
        if active is not None and active in dlgs:
            return active
        modal = [w for w in dlgs if w.isModal() or w.windowModality() != Qt.NonModal]
        return (modal or dlgs)[-1]

    def _attr_map(self, owner):
        m = {}
        try:
            items = list(vars(owner).items())
        except TypeError:
            return m
        for name, val in items:
            if name.startswith("__") or not isinstance(val, QWidget):
                continue
            try:
                if not _is_valid(val):
                    continue
                key = _cpp_ptr(val)
            except Exception:
                continue
            if key not in m or (m[key].startswith("_") and not name.startswith("_")) \
                    or (len(name) < len(m[key]) and not name.startswith("_")):
                m[key] = name
        return m

    def _control_id(self, w, top, attr_map):
        name = attr_map.get(_cpp_ptr(w))
        wid = self._wid(top)
        if name:
            return name if wid == "main" else "%s.%s" % (wid, name)
        v = w.property("aiCtlId")
        if not v:
            self._ctl_seq += 1
            v = "%s#%d" % (wid, self._ctl_seq)
            w.setProperty("aiCtlId", v)
        return str(v)

    def _resolve_control(self, cid):
        cid = str(cid or "").strip()
        if not cid:
            raise ToolError("control_id is required.")
        if "#" in cid:
            for top in self._top_windows():
                for w in top.findChildren(QWidget):
                    try:
                        if w.property("aiCtlId") == cid:
                            # PySide invalidates child wrappers of a C++-created window (message
                            # boxes...) when the window's wrapper is released: keep it alive.
                            self._pin = top
                            return w
                    except RuntimeError:
                        continue
            raise ToolError("Control '%s' no longer exists (its window may have closed). "
                            "Call list_controls again." % cid)
        if "." in cid:
            wid, attr = cid.split(".", 1)
            owner = self._window_by_id(wid)
        else:
            owner, attr = self.win, cid
        w = getattr(owner, attr, None)
        if not isinstance(w, QWidget) or not _is_valid(w):
            raise ToolError("Unknown control '%s'. Call list_controls to see valid ids." % cid)
        return w

    def resolve_for_action(self, cid):
        w = self._resolve_control(cid)
        top = w.window()
        self._pin = top      # see _resolve_control
        _check_user_only(top)
        if top.objectName() == PANEL_OBJECT_NAME or _in_ai_settings(w):
            raise ToolError("AI-control settings can only be changed by the user.")
        return w

    def _is_listable(self, w, top):
        if w.objectName() == OVERLAY_OBJECT_NAME:
            return False
        if isinstance(w, (QScrollBar, QTabBar)):
            return False
        if _in_ai_settings(w):
            return False
        p = w.parentWidget()
        if isinstance(p, (QAbstractSpinBox, QComboBox)):
            return False
        # hidden explicitly (or inside a hidden container) — but pages of inactive tabs count;
        # widgets of child WINDOWS (dialogs parented to this window) belong to those windows.
        cur = w
        while cur is not None and cur is not top:
            if cur.isWindow():
                return False
            par = cur.parentWidget()
            if cur.isHidden() and not isinstance(par, QStackedWidget):
                return False
            cur = par
        return cur is top

    def _tab_path(self, w, top):
        tabs = []
        cur = w
        while cur is not None and cur is not top:
            par = cur.parentWidget()
            if isinstance(par, QStackedWidget) and isinstance(par.parentWidget(), QTabWidget):
                tw = par.parentWidget()
                idx = tw.indexOf(cur)
                if idx >= 0:
                    tabs.append(tw.tabText(idx).replace("&", ""))
            cur = par
        return " > ".join(reversed(tabs))

    def _group_title(self, w, top):
        cur = w.parentWidget()
        while cur is not None and cur is not top:
            if isinstance(cur, QGroupBox) and cur.title():
                return cur.title().replace("&", "")
            cur = cur.parentWidget()
        return ""

    def _nearby_label(self, w):
        """Caption for an unlabeled input: the buddy QLabel, a QFormLayout label, or the
        nearest QLabel to its left on the same row (pure geometry — no layout walking)."""
        par = w.parentWidget()
        if par is None:
            return ""
        try:
            lay = par.layout()
            if isinstance(lay, QFormLayout):
                lab = lay.labelForField(w)
                if isinstance(lab, QLabel):
                    return _plain(lab.text())
        except Exception:
            pass
        best, best_d = "", 1e9
        try:
            g = w.geometry()
            cy = g.center().y()
            for lab in par.findChildren(QLabel, options=Qt.FindDirectChildrenOnly):
                if lab.buddy() is w:
                    return _plain(lab.text())
                if lab.isHidden():
                    continue
                lg = lab.geometry()
                if lg.right() <= g.left() + 2 and abs(lg.center().y() - cy) <= max(10, g.height() * 0.6):
                    d = g.left() - lg.right()
                    if d < best_d:
                        best, best_d = _plain(lab.text()), d
            if not best:     # label directly above (stacked forms)
                for lab in par.findChildren(QLabel, options=Qt.FindDirectChildrenOnly):
                    if lab.isHidden():
                        continue
                    lg = lab.geometry()
                    if 0 <= g.top() - lg.bottom() <= 14 and abs(lg.left() - g.left()) <= 30:
                        best = _plain(lab.text())
                        break
        except Exception:
            pass
        return best[:80]

    def _describe(self, w, top, attr_map, include_values=True):
        kind = _kind(w)
        d = {"id": self._control_id(w, top, attr_map), "kind": kind}
        label = ""
        if isinstance(w, QAbstractButton):
            label = _btn_text(w)
        elif isinstance(w, QGroupBox):
            label = w.title().replace("&", "")
        if not label:
            label = w.accessibleName() or self._nearby_label(w)
        tip = (w.toolTip() or "").strip()
        if not label and tip:
            label = _plain(tip.split("\n")[0])[:80]
        d["label"] = label
        tab = self._tab_path(w, top)
        if tab:
            d["tab"] = tab
        grp = self._group_title(w, top)
        if grp:
            d["group"] = grp
        if tip:
            d["tooltip"] = _plain(tip)[:220]
        if not w.isEnabled():
            d["enabled"] = False
        if include_values:
            d.update(_value_of(w))
        return d

    # ----------------------------------------------------------------- reveal / highlight
    def reveal(self, w, caption=""):
        """Bring w on screen: switch every enclosing tab, scroll it into view, outline it."""
        cur = w
        while cur is not None:
            par = cur.parentWidget()
            if isinstance(par, QStackedWidget) and isinstance(par.parentWidget(), QTabWidget):
                tw = par.parentWidget()
                idx = tw.indexOf(cur)
                if idx >= 0 and tw.currentIndex() != idx:
                    tw.setCurrentIndex(idx)
            cur = par
        cur = w.parentWidget()
        while cur is not None:
            if isinstance(cur, QScrollArea):
                try:
                    cur.ensureWidgetVisible(w, 20, 20)
                except Exception:
                    pass
            cur = cur.parentWidget()
        top = w.window()
        if top is not None and top.isMinimized():
            top.showNormal()
        if self.overlays_on() and w.isVisible():
            _HighlightFrame(w, caption)

    def cursor(self):
        lv = getattr(self.win, "live_view_label", None)
        if lv is None:
            return None
        if self._cursor is None or not _is_valid(self._cursor):
            self._cursor = _AiCursor(lv)
        return self._cursor

    # ----------------------------------------------------------------- viewer mapping
    def _viewer_geom(self):
        win = self.win
        img = getattr(win, "image", None)
        lv = getattr(win, "live_view_label", None)
        if img is None or img.isNull() or lv is None:
            raise ToolError("No image is loaded. Use open_image first.")
        iw, ih = float(img.width()), float(img.height())
        lw, lh = float(lv.width()), float(lv.height())
        if min(iw, ih, lw, lh) <= 0:
            raise ToolError("The image viewer is collapsed; enlarge the window/viewer.")
        s = min(lw / iw, lh / ih)
        ox, oy = (lw - iw * s) / 2.0, (lh - ih * s) / 2.0
        z = lv.zoom_level if lv.zoom_level > 1e-9 else 1.0
        return lv, s, ox, oy, z, lv.pan_offset

    def img_to_widget(self, x, y):
        lv, s, ox, oy, z, pan = self._viewer_geom()
        return QPointF((ox + float(x) * s) * z + pan.x(), (oy + float(y) * s) * z + pan.y())

    def _send_mouse(self, lv, etype, pos, button, buttons, mods):
        gp = lv.mapToGlobal(pos)
        ev = QMouseEvent(etype, pos, QPointF(gp), button, buttons, mods)
        QApplication.sendEvent(lv, ev)

    # ----------------------------------------------------------------- tool dispatch
    def call_tool(self, name, args):
        """Entry point for one MCP tools/call. Returns (content_list, is_error)."""
        real = S.resolve_tool_name(name)
        fn = getattr(self, "t_" + real, None) if real else None
        if fn is None:
            sugg = S.suggest_tools(name)
            msg = "Unknown tool '%s'." % name
            if sugg:
                msg += " Did you mean: %s?" % ", ".join(sugg)
            msg += " Call tools/list (or get_workflow_guide) for the full list."
            return [_text({"error": msg})], True
        name = real
        if not isinstance(args, dict):
            args, problem = S.normalize_arguments(name, args)
            if problem:
                return [_text({"error": problem})], True
        if name in _SMART_TOOLS:
            args = _clean_smart_args(args)
        args, problem = S.normalize_arguments(name, args)
        if problem:
            self.dispatcher.log.emit("error", "✗ %s  bad arguments: %s" % (name, problem[:160]))
            return [_text({"error": problem})], True
        if self.paused and name not in ("wait",):
            return [_text({"error": "The user has PAUSED AI control in the app (AI Control panel). "
                                    "Wait for them to resume."})], True
        if self.settings.get("permission") == "view" and name not in S.READ_ONLY_TOOLS:
            return [_text({"error": "The user set AI control to VIEW ONLY: '%s' changes the app and "
                                    "is not allowed. Read-only tools still work." % name})], True
        summary = _summarize_args(args)
        self.dispatcher.log.emit("call", "▶ %s(%s)" % (name, summary))
        self.dispatcher.activity.emit("%s %s" % (name, summary)[:90])
        t0 = time.time()
        # Read-only tools never wait behind a long action (get_status / screenshot / wait must
        # answer while auto_analyze_gel runs); they still execute on the GUI thread via gui().
        # State-changing tools run one at a time; a second one gives up with a clear "busy"
        # message instead of blocking past the client's request timeout.
        read_only = name in S.READ_ONLY_TOOLS
        locked = False
        if not read_only:
            locked = self._call_lock.acquire(timeout=self.LOCK_WAIT_S)
            if not locked:
                busy = self._busy_with or "another action"
                msg = ("The app is still busy with '%s' (started %.0fs ago). Call wait (or "
                       "get_status) and retry '%s' when it has finished."
                       % (busy, time.time() - (self._busy_since or t0), name))
                self.dispatcher.log.emit("error", "✗ %s  %s" % (name, msg[:120]))
                self.dispatcher.activity.emit("")
                return [_text({"error": msg, "status": "busy"})], True
            self._busy_with, self._busy_since = name, t0
        try:
            res = fn(args)
            is_error = False
        except ToolError as e:
            res, is_error = {"error": str(e)}, True
        except Exception as e:  # noqa: BLE001
            res, is_error = {"error": "%s: %s" % (type(e).__name__, e),
                             "trace": traceback.format_exc(limit=5)}, True
        finally:
            if locked:
                self._busy_with, self._busy_since = None, None
                self._call_lock.release()
        ms = (time.time() - t0) * 1000
        if isinstance(res, _ImageResult):
            content = [{"type": "image", "data": base64.b64encode(res.png).decode("ascii"),
                        "mimeType": "image/png"}, _text(res.meta)]
            brief = "image %s" % res.meta.get("returned_size", "")
        else:
            if isinstance(res, dict) and not is_error and name not in ("wait",):
                bg = self._collect_background()
                if bg:
                    res["finished_in_background"] = bg
                if self.file_dialog_requests:
                    res["skipped_file_choosers"] = list(self.file_dialog_requests)
                    res["hint"] = "Call answer_file_dialog(path) before the click that opens a file chooser."
                    self.file_dialog_requests = []
            content = [_text(res)]
            brief = (res.get("error") if is_error else res.get("status", "ok")) if isinstance(res, dict) else "ok"
        self.dispatcher.log.emit("error" if is_error else "ok",
                                 "%s %s  (%d ms)  %s" % ("✗" if is_error else "✓", name, ms,
                                                         str(brief).split("\n")[0][:160]))
        self.dispatcher.activity.emit("")
        return content, is_error

    # =========================================================================== tools
    # ---- observe -------------------------------------------------------------------
    def t_get_status(self, a):
        def run():
            win = self.win
            img = getattr(win, "image", None)
            st = {"app": "Gel Blot Analyzer",
                  "version": _app_global(win, "APP_VERSION", "?"),
                  "ai_control": {"permission": self.settings.get("permission"),
                                 "step_delay_ms": self.step_delay()}}
            if img is not None and not img.isNull():
                st["image"] = {"path": getattr(win, "image_path", None),
                               "width": img.width(), "height": img.height(),
                               "format": _fmt_name(img), "bit_depth": _bit_depth(img),
                               "grayscale": bool(img.isGrayscale())}
            else:
                st["image"] = None
            st["unsaved_changes"] = bool(getattr(win, "is_modified", False))
            lv = getattr(win, "live_view_label", None)
            if lv is not None:
                st["viewer"] = {"zoom": round(float(lv.zoom_level), 3),
                                "size": [lv.width(), lv.height()]}
            tw = getattr(win, "tab_widget", None)
            if tw is not None:
                st["current_tab"] = tw.tabText(tw.currentIndex())
                st["tabs"] = [tw.tabText(i) for i in range(tw.count())]
            ms = getattr(win, "mode_status_label", None)
            st["armed_tool"] = ms.text() if ms is not None and ms.text() else None
            st["status_bar"] = win.statusBar().currentMessage()
            st["undo_steps"] = max(0, len(getattr(win, "undo_stack", []) or []) - 1)
            st["redo_steps"] = len(getattr(win, "redo_stack", []) or [])
            st["windows"] = self._windows_info()
            return st
        st = self.gui(run)
        inflight = [{"job": j.jid, "action": j.name} for j in self._inflight.values() if not j.event.is_set()]
        if inflight:
            st["actions_waiting_on_dialogs"] = inflight
        if self._busy_with:
            st["busy_with"] = {"tool": self._busy_with,
                               "running_s": round(time.time() - (self._busy_since or time.time()), 1)}
        return st

    def t_get_annotations(self, a):
        def run():
            win = self.win
            cfg = win.get_current_config()
            out = {}
            lm = cfg.get("marker_positions", {})
            out["left_markers"] = {"x": getattr(win, "left_marker_shift_added", 0),
                                   "items": [{"y": _r(p), "label": l} for p, l in lm.get("left", [])]}
            out["right_markers"] = {"x": getattr(win, "right_marker_shift_added", 0),
                                    "items": [{"y": _r(p), "label": l} for p, l in lm.get("right", [])]}
            out["top_markers"] = {"y": getattr(win, "top_marker_shift_added", 0),
                                  "items": [{"x": _r(p), "label": l} for p, l in lm.get("top", [])]}
            out["custom_text"] = [dict(index=i, **{k: (_r(v) if k in ("x", "y") else v) for k, v in m.items()})
                                  for i, m in enumerate(cfg.get("custom_markers", []))]
            shapes = []
            for i, s in enumerate(cfg.get("custom_shapes", [])):
                d = {"index": i}
                for k, v in s.items():
                    d[k] = _jsonable(v)
                shapes.append(d)
            out["shapes"] = shapes
            regions = []
            for d in cfg.get("multi_lane_definitions", []):
                regions.append({"lane_id": d.get("id"), "type": d.get("type"),
                                "points_image": _jsonable(d.get("points_image"))})
            out["lane_regions"] = regions
            out["padding_fields"] = cfg.get("adding_white_space")
            out["font"] = cfg.get("font_options")
            out["image_adjustments"] = _jsonable(cfg.get("image_adjustments"))
            cb = getattr(win, "combo_box", None)
            out["marker_preset"] = cb.currentText() if cb is not None else None
            out["marker_presets"] = sorted((getattr(win, "presets_data", {}) or {}).keys())
            out["preset_values"] = [str(v) for v in getattr(win, "marker_values", []) or []]
            out["top_label_list"] = [str(v) for v in getattr(win, "top_label", []) or []]
            return out
        return self.gui(run)

    def t_get_analysis_results(self, a):
        def run():
            win = self.win
            cfg = win.get_current_config()
            res = _jsonable(cfg.get("densitometry_results", {}))
            out = {"densitometry": res,
                   "standards": {
                       "quantities_text": _safe_text(getattr(win, "standard_protein_values", None)),
                       "areas_text": _safe_text(getattr(win, "standard_protein_areas_text", None)),
                       "quantity_area_pairs": _jsonable(getattr(win, "quantities_peak_area_dict", {}))}}
            # Percent of lane per band (what the results window shows)
            pct = {}
            for lane, areas in (res.get("multi_lane_peak_areas") or {}).items():
                tot = sum(areas) or 0.0
                pct[lane] = [round(100.0 * x / tot, 3) if tot else 0.0 for x in areas]
            if pct:
                out["percent_of_lane"] = pct
            return out
        return self.gui(run)

    # ------------------------------------------------------------------------------------
    # Molecular weight of bands from the ladder labels (the Predict Molecular Weight tool).
    # ------------------------------------------------------------------------------------
    @staticmethod
    def _ladder_sets(items):
        """Marker list [(y, label)] -> list of sets of (y, mw), split where the size rises
        again (a column holding two ladders, e.g. gel above blot)."""
        pts = []
        for y, lab in items or []:
            try:
                pts.append((float(y), float(str(lab).replace(",", "").strip())))
            except (TypeError, ValueError):
                continue
        pts.sort()
        sets, cur = [], []
        for y, v in pts:
            if cur and v > cur[-1][1]:
                sets.append(cur); cur = []
            cur.append((y, v))
        if cur:
            sets.append(cur)
        return [s_ for s_ in sets if len(s_) >= 2]

    def t_predict_molecular_weight(self, a):
        win = self.win
        fit = _app_global(win, "fit_mw_standard_curve")
        ev = _app_global(win, "eval_mw_standard_curve")
        if fit is None or ev is None:
            raise ToolError("The molecular-weight fit is not available in this build.")
        model = str(a.get("model") or "")
        source = str(a.get("source") or "average").lower()

        def run():
            cfg = win.get_current_config()
            mp = cfg.get("marker_positions", {}) or {}
            L, R = self._ladder_sets(mp.get("left")), self._ladder_sets(mp.get("right"))
            if not L and not R:
                raise ToolError("No ladder labels (left/right MW labels) on the image. Label the "
                                "ladder first (label_mw_ladder or auto_analyze_gel).")
            mdl = model or (win.mw_regression_model_combo.currentText()
                            if hasattr(win, "mw_regression_model_combo") else "4-PL")
            lanes = {}
            for d in cfg.get("multi_lane_definitions", []) or []:
                pts = d.get("points_image") or []
                try:
                    if d.get("type") == "rectangle" or (pts and pts[0] == "rectangle"):
                        x0, y0, x1, y1 = [float(v) for v in pts[1:5]]
                        lanes[str(d.get("id"))] = (0.5 * (x0 + x1), y0, y1 - y0)
                    else:
                        xs = [float(p_[0]) for p_ in pts]; ys = [float(p_[1]) for p_ in pts]
                        lanes[str(d.get("id"))] = (sum(xs) / len(xs), min(ys), max(ys) - min(ys))
                except Exception:
                    continue
            xs_sorted = sorted(v[0] for v in lanes.values())
            xl, xr = (xs_sorted[0], xs_sorted[-1]) if xs_sorted else (0.0, 1.0)

            def pick(sets, y):
                if not sets:
                    return None
                return min(sets, key=lambda s_: abs(y - sum(p_[0] for p_ in s_) / len(s_)))

            def curve(pts_):
                ys = sorted(pts_)
                pos = [p_[0] for p_ in ys]; mw = [p_[1] for p_ in ys]
                lo, hi = min(pos), max(pos)
                if hi - lo < 1e-6:
                    return None
                nd = [(y - lo) / (hi - lo) for y in pos]
                import math
                typ, co, r2, err = fit(nd, [math.log10(v) for v in mw], mdl)
                if co is None:
                    return None
                return (typ, co, r2, lo, hi, min(mw), max(mw))

            def mw_at(y, x):
                ls, rs = pick(L, y), pick(R, y)
                if source == "left" or not rs:
                    use = ls
                elif source == "right" or not ls:
                    use = rs
                elif source in ("interpolate", "interpolated"):
                    common = sorted(set(v for _, v in ls) & set(v for _, v in rs))
                    t = 0.0 if xr <= xl else min(1.0, max(0.0, (x - xl) / (xr - xl)))
                    ml = {v: y_ for y_, v in ls}; mr = {v: y_ for y_, v in rs}
                    use = [((1 - t) * ml[v] + t * mr[v], v) for v in common]
                else:                                   # average of left & right (Predict MW)
                    common = sorted(set(v for _, v in ls) & set(v for _, v in rs))
                    ml = {v: y_ for y_, v in ls}; mr = {v: y_ for y_, v in rs}
                    use = [(0.5 * (ml[v] + mr[v]), v) for v in common]
                c = curve(use) if use and len(use) >= 2 else None
                if c is None:
                    return None, None
                typ, co, r2, lo, hi, mn, mx = c
                t = (y - lo) / (hi - lo)
                if 0.0 <= t <= 1.0:
                    lv = float(ev(typ, co, t))
                else:
                    # beyond the ladder: continue the curve as a straight line with the slope
                    # at its edge (a 4-PL cannot be evaluated there), as the app places sizes
                    # outside the ladder; flagged outside_ladder
                    te, h_ = (0.0, 0.02) if t < 0 else (1.0, -0.02)
                    ge, gi = float(ev(typ, co, te)), float(ev(typ, co, te + h_))
                    lv = ge + (gi - ge) / h_ * (t - te)
                import math as _m
                if not _m.isfinite(lv):
                    return None, None
                v = 10 ** lv
                return v, {"r2": round(float(r2), 5), "outside_ladder": bool(y < lo or y > hi)}

            out = []
            if a.get("y") is not None:
                ys = a["y"] if isinstance(a["y"], list) else [a["y"]]
                xq = float(a.get("x", 0.5 * (xl + xr)))
                for y in ys:
                    v, info = mw_at(float(y), xq)
                    out.append(dict({"y": round(float(y), 2), "mw": None if v is None else round(v, 3)}, **(info or {})))
            else:
                res = cfg.get("densitometry_results", {}) or {}
                det = res.get("multi_lane_peak_details") or {}
                want = set(str(v) for v in (a.get("lanes") or []))
                for lid, bands in det.items():
                    if want and str(lid) not in want:
                        continue
                    geo = lanes.get(str(lid))
                    if not geo:
                        continue
                    cx, top, _h = geo
                    for i, b in enumerate(bands or []):
                        y = top + float(b.get("y_coord_in_lane_image", 0.0))
                        v, info = mw_at(y, cx)
                        out.append(dict({"lane": int(lid) if str(lid).isdigit() else lid, "band": i + 1,
                                         "y": round(y, 2), "area": round(float(b.get("area", 0.0)), 3),
                                         "mw": None if v is None else round(v, 3)}, **(info or {})))
                if not out:
                    raise ToolError("No densitometry bands to size. Run auto_analyze_gel first, or "
                                    "pass y=[image rows].")
            return {"model": mdl, "source": source, "bands": out,
                    "how_to_read": "mw is in the ladder's units (e.g. kDa); outside_ladder = the band "
                                   "lies beyond the ladder's first or last label (extrapolated)."}
        return self._with_status(self.gui(run))

    # ------------------------------------------------------------------------------------
    # Batch: several gel images (a folder or a list) analyzed one after another with the same
    # one-call path, each with its own lane count / standards, results written per image.
    # ------------------------------------------------------------------------------------
    _BATCH_EXT = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".scn")

    def t_batch_analyze(self, a):
        import time as _time
        files = []
        if a.get("paths"):
            files = [os.path.abspath(os.path.expanduser(str(p_))) for p_ in a["paths"]]
        elif a.get("folder"):
            folder = os.path.abspath(os.path.expanduser(str(a["folder"])))
            if not os.path.isdir(folder):
                raise ToolError("Folder not found: %s" % folder)
            for name in sorted(os.listdir(folder), key=str.lower):
                low = name.lower()
                if name.startswith(".") or not low.endswith(self._BATCH_EXT):
                    continue
                if low.endswith(("_modified.png", "_modified.tif", "_modified.jpg")):
                    continue                    # GBA's own annotated exports: labels are in the pixels
                files.append(os.path.join(folder, name))
        if not files:
            raise ToolError("Give folder=<folder with gel images> or paths=[image files].")
        missing = [f for f in files if not os.path.isfile(f)]
        if missing:
            raise ToolError("Not found: %s" % ", ".join(missing))
        out_dir = os.path.abspath(os.path.expanduser(str(a.get("output_folder") or
                                  os.path.join(os.path.dirname(files[0]), "GBA_batch_results"))))
        os.makedirs(out_dir, exist_ok=True)
        per = a.get("per_image") or {}
        keys = ("expected_lanes", "ladder_values", "ladder_lanes", "standards", "model", "lane_labels",
                "tune_settings", "min_snr", "rolling_ball_radius", "lanes_from_display",
                "ladder_from_display")
        defaults = {k: a[k] for k in keys if a.get(k) is not None}
        summary, t_all = [], _time.time()
        # Every image starts from the SAME settings: what one image tunes (Min Prominence,
        # Auto rolling-ball radius, display-image options) must not carry over to the next.
        import copy as _copy
        win = self.win
        _base_state = {k: _copy.deepcopy(getattr(win, k, None)) for k in
                       ("peak_dialog_settings", "persist_peak_settings_enabled",
                        "lanes_from_display", "ladder_bands_from_display")}
        for i, path in enumerate(files):
            for _k, _v in _base_state.items():
                try:
                    setattr(win, _k, _copy.deepcopy(_v))
                except Exception:
                    pass
            base = os.path.splitext(os.path.basename(path))[0]
            opt = dict(defaults)
            ov = per.get(os.path.basename(path)) or per.get(base) or {}
            opt.update({k: v for k, v in ov.items() if k in keys})
            rec = {"index": i + 1, "file": path, "settings": opt}
            t0 = _time.time()
            try:
                self._note_progress("batch %d/%d: %s" % (i + 1, len(files), os.path.basename(path)))
                args = {"path": path}
                for k in ("expected_lanes", "ladder_values", "ladder_lanes", "lane_labels",
                          "tune_settings", "min_snr", "rolling_ball_radius", "lanes_from_display",
                          "ladder_from_display"):
                    if opt.get(k) is not None:
                        args[k] = opt[k]
                r = self.t_auto_analyze_gel(args)
                if not isinstance(r, dict) or r.get("status") not in ("done", None):
                    rec.update(status=(r or {}).get("status", "failed"),
                               note=(r or {}).get("question") or (r or {}).get("summary"))
                    summary.append(rec); continue
                res = (r.get("results") or {}).get("lanes") or {}
                rec["lanes"] = len(res)
                rec["bands_per_lane"] = {k: v.get("bands") for k, v in res.items()}
                rec["ladder_lanes"] = (r.get("wizard") or {}).get("ladder_lanes")
                if r.get("assumed"):
                    rec["assumed"] = r["assumed"]
                warn = [b.get("warning") for b in (r.get("band_cleanup") or []) if isinstance(b, dict) and b.get("warning")]
                if warn:
                    rec["warnings"] = warn
                if opt.get("standards"):
                    q = self.t_quantify_with_standards({"standards": opt["standards"],
                                                        "model": opt.get("model") or "Linear"})
                    qr = (q or {}).get("result") or q or {}
                    rec["standard_curve"] = {"model": qr.get("model"), "fit": qr.get("fit")}
                    rec["amounts"] = {k: v.get("quantities") for k, v in (qr.get("lanes") or {}).items()
                                      if v.get("role") == "sample"}
                try:
                    mw = self.t_predict_molecular_weight({})
                    rec["band_sizes"] = [{k: b[k] for k in ("lane", "band", "mw", "outside_ladder") if k in b}
                                         for b in (mw.get("bands") or [])]
                except Exception as e:  # noqa: BLE001
                    rec["band_sizes_note"] = str(e)
                x = self.t_export_results({"path": os.path.join(out_dir, base + "_results.xlsx"),
                                           "overwrite": True})
                rec["results_file"] = (x.get("files") or [None])[0]
                det = ((self.t_get_analysis_results({}).get("densitometry") or {})
                       .get("multi_lane_peak_details") or {})
                rec["saturated_bands"] = [{"lane": lid, "band": j + 1,
                                           "clipped_fraction": round(float(bd.get("saturation_fraction") or 0), 4)}
                                          for lid, bl in det.items() for j, bd in enumerate(bl or [])
                                          if bd.get("is_saturated")]
                if a.get("save_images", True):
                    sv = self.t_save_image({"path": os.path.join(out_dir, base + ".png"), "overwrite": True})
                    rec["image_files"] = sv.get("files")
                rec["status"] = "done"
            except Exception as e:  # noqa: BLE001
                rec.update(status="failed", error="%s: %s" % (type(e).__name__, e))
            rec["seconds"] = round(_time.time() - t0, 1)
            summary.append(rec)
        for _k, _v in _base_state.items():          # leave the user's settings as they were
            try:
                setattr(win, _k, _copy.deepcopy(_v))
            except Exception:
                pass
        done = sum(1 for r_ in summary if r_.get("status") == "done")
        return {"status": "done", "images": len(files), "analyzed": done,
                "seconds": round(_time.time() - t_all, 1), "output_folder": out_dir, "results": summary,
                "summary": "%d of %d images analyzed; results in %s" % (done, len(files), out_dir)}

    def _note_progress(self, text):
        try:
            self.gui(lambda: self.win.statusBar().showMessage("AI batch: " + text, 8000))
        except Exception:
            pass

    def t_screenshot(self, a):
        target = a.get("target") or "image"
        max_size = int(a.get("max_size") or 1280)

        def run():
            win = self.win
            meta = {"target": target}
            hidden = self._hide_overlays()
            try:
                if target == "image":
                    # Same as the user sees: densitometry boxes only while they are shown
                    # (Analysis tab > Show / Hide Markers).
                    img = win._render_annotated_gel_qimage(
                        render_scale=1, draw_densitometry_boxes=bool(getattr(win, "markers_visible", True)))
                    if img is None or img.isNull():
                        raise ToolError("No image is loaded.")
                    iw, ih = img.width(), img.height()
                    out = _fit(img, max_size)
                    k = out.width() / float(iw)
                    if a.get("grid"):
                        out = _draw_grid(out, k, iw, ih, a.get("grid_step"))
                    meta.update({"image_size": [iw, ih], "returned_size": [out.width(), out.height()],
                                 "scale": round(k, 5),
                                 "note": "Image coordinates = returned pixel / scale. Lane regions "
                                         "(if any) are drawn as boxes."})
                elif target == "viewer":
                    lv = win.live_view_label
                    out = _fit(lv.grab().toImage(), max_size)
                    meta["returned_size"] = [out.width(), out.height()]
                elif target == "window":
                    out = _fit(win.grab().toImage(), max_size)
                    meta["returned_size"] = [out.width(), out.height()]
                else:
                    w = self._window_by_id(a["window_id"]) if a.get("window_id") else self._front_dialog()
                    out = _fit(w.grab().toImage(), max_size)
                    meta.update({"window_id": self._wid(w), "title": w.windowTitle(),
                                 "returned_size": [out.width(), out.height()]})
                return _ImageResult(_png(out), meta)
            finally:
                for w in hidden:
                    try:
                        w.show()
                    except Exception:
                        pass
        return self.gui(run, timeout=60)

    def _hide_overlays(self):
        hidden = []
        for top in QApplication.topLevelWidgets():
            try:
                for w in top.findChildren(QWidget, OVERLAY_OBJECT_NAME):
                    if w.isVisible():
                        w.hide()
                        hidden.append(w)
            except RuntimeError:
                continue
        return hidden

    def t_list_windows(self, a):
        return {"windows": self.gui(self._windows_info)}

    def t_list_controls(self, a):
        def run():
            top = self._window_by_id(a.get("window_id") or "main")
            amap = self._attr_map(top)
            tab_f = (a.get("tab") or "").lower()
            q = (a.get("query") or "").lower()
            inc_labels = bool(a.get("include_labels"))
            inc_dis = a.get("include_disabled", True)
            limit = int(a.get("limit") or 250)
            out, total = [], 0
            types = _INPUT_TYPES + ((QLabel,) if inc_labels else ())
            for w in top.findChildren(QWidget):
                try:
                    if not isinstance(w, types):
                        continue
                    if isinstance(w, QGroupBox) and not w.isCheckable():
                        continue
                    if isinstance(w, QLabel) and (not w.text().strip() or isinstance(w.parentWidget(), QAbstractButton)):
                        continue
                    if not self._is_listable(w, top):
                        continue
                    if not inc_dis and not w.isEnabled():
                        continue
                    d = self._describe(w, top, amap)
                    if tab_f and tab_f not in d.get("tab", "").lower():
                        continue
                    if q:
                        hay = " ".join(str(d.get(k, "")) for k in ("id", "label", "tooltip", "group", "tab", "text")).lower()
                        if q not in hay:
                            continue
                    total += 1
                    if len(out) < limit:
                        out.append(d)
                except RuntimeError:
                    continue
            res = {"window_id": self._wid(top), "title": top.windowTitle(), "controls": out}
            if total > len(out):
                res["truncated"] = "%d of %d shown — narrow with tab/query or raise limit." % (len(out), total)
            return res
        return self.gui(run, timeout=30)

    def t_read_table(self, a):
        def run():
            w = self._resolve_control(a["control_id"])
            if not isinstance(w, QTableView):
                raise ToolError("'%s' is not a table." % a["control_id"])
            m = w.model()
            if m is None:
                return {"rows": []}
            cols = m.columnCount()
            hdr = [str(m.headerData(c, Qt.Horizontal) or "") for c in range(cols)]
            rows = []
            for r in range(min(m.rowCount(), int(a.get("max_rows") or 500))):
                rows.append([_cell(m.index(r, c).data()) for c in range(cols)])
            return {"columns": hdr, "rows": rows, "row_count": m.rowCount()}
        return self.gui(run)

    def t_list_menu_actions(self, a):
        def run():
            out, seen = [], set()
            for act in self._all_actions():
                key = _act_name(act)
                if not key or key in seen:
                    continue
                seen.add(key)
                d = {"action": key, "enabled": act.isEnabled()}
                if act.menu() is not None:
                    continue
                if act.isCheckable():
                    d["checked"] = act.isChecked()
                sc = act.shortcut().toString(QKeySequence.NativeText)
                if sc:
                    d["shortcut"] = sc
                tip = (act.toolTip() or "").split("\n")[0]
                if tip and tip.replace("&", "") != key:
                    d["tooltip"] = tip[:160]
                out.append(d)
            return {"actions": out}
        return self.gui(run)

    def _all_actions(self):
        acts = []
        mb = self.win.menuBar()
        for top in mb.actions():
            m = top.menu()
            if m is not None:
                for act in m.actions():
                    if not act.isSeparator():
                        acts.append(act)
        for act in self.win.findChildren(QAction):
            if not act.isSeparator() and act.text():
                acts.append(act)
        return acts

    # ---- generic UI -------------------------------------------------------------------
    def _paced(self, job, w, caption, do, resolve=None):
        """Reveal+highlight w now, perform `do` after the step delay (live preview).

        `resolve` (optional) re-fetches the widget when the delay ends and `do` then receives
        it: Python wrappers of C++-created widgets (message-box buttons...) are invalidated by
        PySide whenever the same object is fetched again, so they must not be held across
        the delay."""
        self.reveal(w, caption)
        delay = self.step_delay()

        def go():
            self.ai_depth += 1
            try:
                job.finish(do(resolve()) if resolve is not None else do())
            except ToolError as e:
                job.fail(e)
            except Exception as e:  # noqa: BLE001
                job.fail(ToolError("%s: %s\n%s" % (type(e).__name__, e, traceback.format_exc(limit=8))))
            finally:
                self.ai_depth -= 1
        if delay:
            QTimer.singleShot(delay, go)
        else:
            go()

    def t_set_control(self, a):
        cid, value = a.get("control_id"), a.get("value")

        def start(job):
            w = self.resolve_for_action(cid)
            if not w.isEnabled():
                raise ToolError("Control '%s' is disabled right now." % cid)
            self._paced(job, w, "AI: set", lambda ww: _set_value(ww, value),
                        resolve=lambda: self.resolve_for_action(cid))
        res = self.action(start, "set_control", is_async=True)
        res["control"] = self.gui(lambda: _value_of(self._resolve_control(cid))) \
            if res.get("status") == "done" and _alive(self, cid) else None
        return self._with_status(res)

    def t_click_control(self, a):
        cid = a.get("control_id")

        def start(job):
            w = self.resolve_for_action(cid)
            if not isinstance(w, (QAbstractButton, QGroupBox)):
                raise ToolError("'%s' is a %s, not a button; use set_control." % (cid, _kind(w)))
            if not w.isEnabled():
                raise ToolError("Button '%s' is disabled right now." % cid)

            def do(ww):
                if isinstance(ww, QGroupBox):
                    ww.setChecked(not ww.isChecked())
                    return {"checked": ww.isChecked()}
                checkable = ww.isCheckable()
                ptr = _cpp_ptr(ww)
                ww.click()
                if checkable:
                    try:
                        again = self._resolve_control(cid)
                        if _cpp_ptr(again) == ptr:
                            return {"checked": again.isChecked()}
                    except (ToolError, RuntimeError):
                        pass
                return None
            self._paced(job, w, "AI: click", do, resolve=lambda: self.resolve_for_action(cid))
        return self._with_status(self.action(start, "click_control", is_async=True, timeout=45,
                                             auto_ok_info=bool(a.get("_auto_ok")),
                                             auto_answers=a.get("_auto_answers")))

    def t_select_tab(self, a):
        name = (a.get("tab") or "").lower()

        def run():
            top = self._window_by_id(a.get("window_id") or "main")
            for tw in top.findChildren(QTabWidget):
                for i in range(tw.count()):
                    if name in tw.tabText(i).replace("&", "").lower():
                        self.reveal(tw)
                        tw.setCurrentIndex(i)
                        return {"tab": tw.tabText(i)}
            raise ToolError("No tab matching '%s'." % a.get("tab"))
        return self._with_status(self.action(run, "select_tab"))

    def t_trigger_menu_action(self, a):
        want = _norm(a.get("action"))

        def start(job):
            cand = [act for act in self._all_actions() if _norm(_act_name(act)) == want]
            if not cand:
                cand = [act for act in self._all_actions() if want and want in _norm(_act_name(act))]
            if not cand:
                raise ToolError("No menu/toolbar command named '%s'. Call list_menu_actions." % a.get("action"))
            act = cand[0]
            if not act.isEnabled():
                raise ToolError("'%s' is disabled right now." % _act_name(act))
            self.win.statusBar().showMessage("AI ▸ " + _act_name(act), 2500)

            def do():
                if act.isCheckable() and "checked" in a:
                    if act.isChecked() != bool(a["checked"]):
                        act.trigger()
                else:
                    act.trigger()
                return {"action": _act_name(act), **({"checked": act.isChecked()} if act.isCheckable() else {})}
            delay = self.step_delay()
            QTimer.singleShot(delay, lambda: self._finish_with(job, do))
        return self._with_status(self.action(start, "trigger_menu_action", is_async=True, timeout=45))

    def _finish_with(self, job, do):
        self.ai_depth += 1
        try:
            job.finish(do())
        except ToolError as e:
            job.fail(e)
        except Exception as e:  # noqa: BLE001
            job.fail(ToolError("%s: %s" % (type(e).__name__, e)))
        finally:
            self.ai_depth -= 1

    def _press_dialog_button(self, wid, texts):
        w = self._window_by_id(wid) if wid else self._front_dialog()
        self._pin = w        # keep the dialog's wrapper alive while its buttons are used
        _check_user_only(w)
        if isinstance(texts, str):
            texts = [texts]
        wanted = [_norm(t) for t in texts]
        # ONE fetch, used immediately (see _paced about invalidated wrappers)
        vis = [b for b in w.findChildren(QPushButton) if b.isVisibleTo(w)]
        for want in wanted:
            for b in vis:
                if _norm(_btn_text(b)) == want:
                    return b, w
        for want in wanted:
            for b in vis:
                if want and want in _norm(_btn_text(b)):
                    return b, w
        raise ToolError("No button %s in '%s'. Available: %s"
                        % (texts, w.windowTitle(), [_btn_text(b) for b in vis]))

    def t_respond_to_dialog(self, a):
        wid, text = a.get("window_id"), a.get("button")

        def start(job):
            b, w = self._press_dialog_button(wid, [text])
            label = _btn_text(b)
            wid_now = self._wid(w)
            info = {"pressed": label, "dialog": w.windowTitle() or wid_now}
            self._paced(job, b, "AI: " + label, lambda bb: (bb.click(), info)[1],
                        resolve=lambda: self._press_dialog_button(wid_now, [label])[0])
        res = self.action(start, "respond_to_dialog", is_async=True, timeout=60)
        self._settle(res)
        return self._with_status(res)

    def t_close_window(self, a):
        def run():
            w = self._window_by_id(a.get("window_id"))
            if w is self.win:
                raise ToolError("The AI cannot close the main window.")
            _check_user_only(w)
            if isinstance(w, QDialog):
                w.reject()
            else:
                w.close()
            return {"closed": a.get("window_id")}
        res = self.action(run, "close_window")
        self._settle(res)
        return self._with_status(res)

    def t_press_keys(self, a):
        keys = a.get("keys") or ""

        def run():
            seq = QKeySequence(keys)
            if seq.isEmpty():
                raise ToolError("Could not parse keys '%s'." % keys)
            top = self._window_by_id(a.get("window_id")) if a.get("window_id") else (
                QApplication.activeModalWidget() or self.win)
            # 1) a command bound to this shortcut
            for act in top.findChildren(QAction) + (self._all_actions() if top is self.win else []):
                if act.isEnabled() and any(s == seq for s in act.shortcuts()):
                    act.trigger()
                    return {"triggered": _act_name(act)}
            for sc in top.findChildren(QShortcut):
                if sc.isEnabled() and sc.key() == seq:
                    sc.activated.emit()
                    return {"triggered_shortcut": keys}
            # 2) plain key events to the focused widget (or the window)
            comb = seq[0]
            key = comb.key()
            mods = comb.keyboardModifiers()
            target = QApplication.focusWidget()
            if target is None or target.window() is not top:
                target = top
            kv = key.value if hasattr(key, "value") else int(key)
            plain = mods in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier)
            text = chr(kv) if (plain and 32 <= kv < 127) else ""
            if text and mods == Qt.KeyboardModifier.NoModifier:
                text = text.lower()
            for et in (QEvent.KeyPress, QEvent.KeyRelease):
                QApplication.sendEvent(target, QKeyEvent(et, kv, mods, text))
            return {"sent": keys, "to": type(target).__name__}
        return self._with_status(self.action(run, "press_keys"))

    def t_answer_file_dialog(self, a):
        path = os.path.expanduser(str(a.get("path") or ""))
        if not path:
            raise ToolError("path is required.")
        filt = a.get("file_filter") or _IMAGE_EXT_FILTERS.get(os.path.splitext(path)[1].lower(), "")
        self.file_answers.append((path, filt))
        return {"queued": path, "pending_answers": len(self.file_answers)}

    # ---- viewer ----------------------------------------------------------------------
    def _mods(self, names):
        m = Qt.KeyboardModifier.NoModifier
        table = {"shift": Qt.ShiftModifier, "ctrl": Qt.ControlModifier,
                 "alt": Qt.AltModifier, "meta": Qt.MetaModifier}
        for n in names or []:
            m |= table.get(str(n).lower(), Qt.KeyboardModifier.NoModifier)
        return m

    def t_viewer_click(self, a):
        x, y = float(a["x"]), float(a["y"])
        btn = Qt.RightButton if a.get("button") == "right" else Qt.LeftButton
        mods = self._mods(a.get("modifiers"))
        dbl = bool(a.get("double_click"))

        def start(job):
            pos = self.img_to_widget(x, y)
            lv = self.win.live_view_label
            cur = self.cursor() if self.overlays_on() else None
            if cur is not None:
                cur.move_to(pos)

            def do():
                if cur is not None:
                    cur.move_to(pos, pressed=True, ripple=True)
                self._send_mouse(lv, QEvent.MouseMove, pos, Qt.NoButton, Qt.NoButton, mods)
                self._send_mouse(lv, QEvent.MouseButtonPress, pos, btn, btn, mods)
                self._send_mouse(lv, QEvent.MouseButtonRelease, pos, btn, Qt.NoButton, mods)
                if dbl:
                    self._send_mouse(lv, QEvent.MouseButtonDblClick, pos, btn, btn, mods)
                    self._send_mouse(lv, QEvent.MouseButtonRelease, pos, btn, Qt.NoButton, mods)
                if cur is not None and _is_valid(cur):
                    cur.move_to(pos)
                return {"clicked_image_xy": [x, y]}
            delay = self.step_delay()
            QTimer.singleShot(delay, lambda: self._finish_with(job, do))
        return self._with_status(self.action(start, "viewer_click", is_async=True, timeout=45,
                                             auto_ok_info=bool(a.get("_auto_ok"))))

    def t_viewer_drag(self, a):
        pts = [(float(p[0]), float(p[1])) for p in (a.get("points") or [])]
        if len(pts) < 2:
            raise ToolError("points needs at least 2 [x, y] pairs.")
        dur = int(a.get("duration_ms", 400))
        btn = Qt.RightButton if a.get("button") == "right" else Qt.LeftButton
        mods = self._mods(a.get("modifiers"))
        return self._with_status(self.action(lambda job: self._drag(job, pts, dur, btn, mods),
                                             "viewer_drag", is_async=True, timeout=45 + dur / 1000.0,
                                             auto_ok_info=bool(a.get("_auto_ok"))))

    def _drag(self, job, pts, dur, btn, mods, after=None):
        """Animated press → moves → release on the viewer (GUI thread)."""
        lv = self.win.live_view_label
        wpts = [self.img_to_widget(x, y) for x, y in pts]
        # interpolate so tools that rely on many move events see a smooth drag
        path = []
        for (p0, p1) in zip(wpts, wpts[1:]):
            n = max(2, int(max(abs(p1.x() - p0.x()), abs(p1.y() - p0.y())) / 6))
            for i in range(n):
                t = i / float(n)
                path.append(QPointF(p0.x() + (p1.x() - p0.x()) * t, p0.y() + (p1.y() - p0.y()) * t))
        path.append(wpts[-1])
        cur = self.cursor() if self.overlays_on() else None
        steps = len(path)
        interval = int(dur / steps) if dur > 0 else 0
        state = {"i": 0}

        def press():
            if cur is not None:
                cur.move_to(path[0], pressed=True, ripple=True)
            self._send_mouse(lv, QEvent.MouseMove, path[0], Qt.NoButton, Qt.NoButton, mods)
            self._send_mouse(lv, QEvent.MouseButtonPress, path[0], btn, btn, mods)

        def step():
            i = state["i"] = state["i"] + 1
            if i < steps:
                if cur is not None and _is_valid(cur):
                    cur.move_to(path[i], pressed=True)
                self._send_mouse(lv, QEvent.MouseMove, path[i], Qt.NoButton, btn, mods)
                return False
            self._send_mouse(lv, QEvent.MouseButtonRelease, path[-1], btn, Qt.NoButton, mods)
            if cur is not None and _is_valid(cur):
                cur.move_to(path[-1])
            return True

        def run_steps():
            # executed under ai_depth via _finish_with-like guard
            try:
                self.ai_depth += 1
                done = step()
            except Exception as e:  # noqa: BLE001
                self.ai_depth -= 1
                job.fail(ToolError("%s: %s" % (type(e).__name__, e)))
                return
            self.ai_depth -= 1
            if done:
                if after is not None:
                    self._finish_with(job, after)
                else:
                    job.finish({"dragged_image_points": [list(p) for p in pts]})
            else:
                QTimer.singleShot(interval, run_steps)

        def begin():
            try:
                self.ai_depth += 1
                press()
            except Exception as e:  # noqa: BLE001
                job.fail(ToolError("%s: %s" % (type(e).__name__, e)))
                return
            finally:
                self.ai_depth -= 1
            QTimer.singleShot(interval, run_steps)

        if cur is not None:
            cur.move_to(path[0])
        QTimer.singleShot(self.step_delay(), begin)

    def t_set_view(self, a):
        def run():
            win = self.win
            lv = win.live_view_label
            if a.get("reset"):
                win.reset_view()
            else:
                lv0, s, ox, oy, z, pan = self._viewer_geom()
                if a.get("zoom") is not None:
                    lv.zoom_level = max(lv.MIN_ZOOM, min(lv.MAX_ZOOM, float(a["zoom"])))
                z = lv.zoom_level
                if a.get("center_x") is not None and a.get("center_y") is not None:
                    lx = ox + float(a["center_x"]) * s
                    ly = oy + float(a["center_y"]) * s
                    lv.pan_offset = QPointF(lv.width() / 2.0 - lx * z, lv.height() / 2.0 - ly * z)
                for act in ("pan_left_action", "pan_right_action", "pan_up_action", "pan_down_action"):
                    if hasattr(win, act):
                        getattr(win, act).setEnabled(lv.is_view_transformed())
                win.update_live_view()
            return {"zoom": round(lv.zoom_level, 3), "pan": [lv.pan_offset.x(), lv.pan_offset.y()]}
        return self._with_status(self.action(run, "set_view"))

    # ---- files ----------------------------------------------------------------------
    @staticmethod
    def _repair_path(path):
        """Small models retype long paths with typos or the wrong case. Walk the path one component
        at a time; a missing component is replaced only by a single, clearly closest sibling
        (case-insensitive equality, or difflib ratio >= 0.85 with a runner-up at least 0.05 lower).
        Returns the repaired existing path, or None."""
        import difflib
        parts = os.path.normpath(path).split(os.sep)
        cur = os.sep if path.startswith(os.sep) else ""
        for comp in parts:
            if comp in ("", "."):
                continue
            cand = os.path.join(cur, comp) if cur else comp
            if os.path.exists(cand):
                cur = cand
                continue
            try:
                sibs = os.listdir(cur or ".")
            except OSError:
                return None
            exact = [x for x in sibs if x.lower() == comp.lower()]
            if len(exact) == 1:
                cur = os.path.join(cur, exact[0]); continue
            sc = sorted(((difflib.SequenceMatcher(None, comp.lower(), x.lower()).ratio(), x) for x in sibs), reverse=True)
            if not sc or sc[0][0] < 0.85 or (len(sc) > 1 and sc[0][0] - sc[1][0] < 0.05):
                return None
            cur = os.path.join(cur, sc[0][1])
        return cur if os.path.isfile(cur) else None

    def t_open_image(self, a):
        path = os.path.abspath(os.path.expanduser(str(a.get("path") or "")))
        repaired_from = None
        if not os.path.isfile(path):
            fixed = self._repair_path(path)
            if not fixed:
                raise ToolError("File not found: %s. Check the path (copy it exactly); do not continue "
                                "as if the image were open." % path)
            repaired_from, path = path, fixed
        self._path_repaired_from = repaired_from

        def run():
            win = self.win
            unsaved = bool(getattr(win, "is_modified", False))
            if self.autonomous():
                win.is_modified = False          # Full control: no unsaved-changes prompt
            elif not win.prompt_save_if_needed():
                return {"opened": False, "note": "Cancelled at the unsaved-changes prompt."}
            # Full control: a copied Image 1/2 is kept over a project's saved layer, no prompt.
            win._open_without_prompts = self.autonomous()
            try:
                win.open_image_from_path(path)
            finally:
                win._open_without_prompts = False
            img = win.image
            if img is None or img.isNull():
                raise ToolError("The app could not open %s" % path)
            out = {"opened": path, "width": img.width(), "height": img.height(),
                   "bit_depth": _bit_depth(img)}
            if unsaved and self.autonomous():
                out["note_unsaved"] = ("The previous image had unsaved changes; they were not saved "
                                       "(Full control does not stop to ask).")
            if repaired_from:
                out["note"] = "The path given did not exist; opened the closest match instead: %s" % path
            return out
        return self._with_status(self.action(run, "open_image", timeout=120))

    def t_save_image(self, a):
        path = os.path.abspath(os.path.expanduser(str(a.get("path") or "")))
        ext = os.path.splitext(path)[1].lower()
        if ext not in (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"):
            raise ToolError("path must end in .png, .tif, .jpg or .bmp")
        if not os.path.isdir(os.path.dirname(path)):
            raise ToolError("Folder does not exist: %s" % os.path.dirname(path))
        self.file_answers = [(path, _IMAGE_EXT_FILTERS[ext])]
        answers = [(r"^Saved\b|saved successfully", ["OK"])]
        if a.get("overwrite"):
            answers.insert(0, (r"exist|overwrite|replace", ["Yes", "Overwrite", "Replace", "Save", "OK"]))

        def run():
            ok = self.win.save_image()
            base = os.path.splitext(path)[0].replace("_original", "").replace("_modified", "")
            sfx = ".tif" if ext == ".tiff" else ext
            files = [p for p in (base + "_original" + sfx, base + "_modified" + sfx, base + "_config.txt")
                     if os.path.exists(p)]
            return {"saved": bool(ok), "files": files}
        res = self.action(run, "save_image", timeout=180, auto_answers=answers)
        self.file_answers = []
        return self._with_status(res)

    def t_export_pptx(self, a):
        path = os.path.abspath(os.path.expanduser(str(a.get("path") or "")))
        if not path.lower().endswith(".pptx"):
            path += ".pptx"
        if os.path.exists(path) and not a.get("overwrite"):
            raise ToolError("%s exists. Pass overwrite=true to replace it." % path)
        self.file_answers = [(path, _IMAGE_EXT_FILTERS[".pptx"])]
        answers = [(r"exist|overwrite|replace", ["Yes", "Replace", "OK"]),
                   (r"export(ed)?\b.*(success|saved)|saved", ["OK"])]

        def run():
            self.win.save_image_pptx()
            return {"exported": os.path.exists(path), "path": path}
        res = self.action(run, "export_pptx", timeout=180, auto_answers=answers)
        self.file_answers = []
        return self._with_status(res)

    # ---- editing --------------------------------------------------------------------
    def t_history(self, a):
        n = int(a.get("steps") or 1)
        act = a.get("action")

        def run():
            win = self.win
            fn = win.undo_action_m if act == "undo" else win.redo_action_m
            for _ in range(n):
                fn()
            return {act: n, "undo_steps": max(0, len(win.undo_stack) - 1), "redo_steps": len(win.redo_stack)}
        return self._with_status(self.action(run, "history"))

    _OPS = {"invert": "invert_image", "flip_vertical": "flip_vertical",
            "flip_horizontal": "flip_horizontal", "grayscale": "convert_to_black_and_white",
            "to_8bit": "convert_to_8bit_depth", "optimize_levels": "optimize_levels",
            "reset_adjustments": "reset_all_adjustments", "reset_image": None,
            "straighten": None, "rotate": None}

    def _rotate_image(self, op, a):
        """straighten: measure the tilt (GEL.estimate_rotation) and rotate by it; rotate: rotate
        by angle_deg. Both use the Transform tab's real Rotation slider + Apply (align_image),
        in 0.05 deg steps, so the step shows in the window and is one undo."""
        est = None
        if op == "straighten":
            est = GEL.estimate_rotation(self.gui(self._tilt_image, timeout=60))
            angle = float(est["angle_deg"])
        else:
            if a.get("angle_deg") is None:
                raise ToolError("rotate needs angle_deg (degrees; + turns the image clockwise).")
            angle = float(a["angle_deg"])
        if abs(angle) > 180:
            raise ToolError("angle_deg must be between -180 and 180.")

        def run():
            win = self.win
            if not win._has_image():
                raise ToolError("No image is loaded.")
            if win.left_markers or win.right_markers or win.top_markers:
                raise ToolError("Rotate before labelling: rotation clears the ladder and lane "
                                "labels (they are aligned to the image axes). Rotate or straighten "
                                "first, then call label_mw_ladder / auto_analyze_gel.")
            before = [win.image_master.width(), win.image_master.height()]
            steps = int(round(angle * 20.0))
            if steps == 0:
                return {"operation": op, "angle_deg": 0.0, "rotated": False,
                        "note": "The image is already level (tilt < 0.05 deg).", "estimate": est}
            self.reveal(win.orientation_slider, "AI: rotate %+.2f°" % (steps / 20.0))
            _set_value(win.orientation_slider, steps)
            win.align_button.click()
            img = win.image
            return {"operation": op, "angle_deg": steps / 20.0, "rotated": True,
                    "image_before": before, "image": [img.width(), img.height()] if img is not None else None,
                    "estimate": est,
                    "note": "The canvas grew to hold the rotated image (transparent corners); "
                            "crop to the gel next. Image coordinates have changed."}
        return self._with_status(self.action(run, "image_operation", timeout=90))

    def t_image_operation(self, a):
        op = a.get("operation")
        if op not in self._OPS:
            raise ToolError("Unknown operation '%s'." % op)
        if op in ("straighten", "rotate"):
            return self._rotate_image(op, a)

        def run():
            win = self.win
            if not win._has_image():
                raise ToolError("No image is loaded.")
            if op == "reset_image" and self.autonomous():
                win.reset_image()
            elif op == "reset_image":
                mb = QMessageBox(QMessageBox.Warning, "AI request — Reset Image",
                                 "The AI wants to reset the image and remove ALL edits and "
                                 "annotations. Allow?", QMessageBox.Yes | QMessageBox.No, win)
                mb.setDefaultButton(QMessageBox.No)
                mb.setProperty("gbaUserOnly", True)
                r = mb.exec()
                mb.deleteLater()
                if r != QMessageBox.Yes:
                    return {"reset": False, "note": "Declined."}
                win.reset_image()
            else:
                getattr(win, self._OPS[op])()
            img = win.image
            return {"operation": op, "image": [img.width(), img.height()] if img is not None else None}
        return self._with_status(self.action(run, "image_operation", timeout=90))

    def t_adjust_levels(self, a):
        def start(job):
            win = self.win
            if not win._has_image():
                raise ToolError("No image is loaded.")
            cb = getattr(win, "adjustment_context_combo", None)
            if cb is not None and cb.currentText() != "Main Image":
                cb.setCurrentText("Main Image")
            todo = []
            if a.get("black_point") is not None:
                todo.append((win.black_point_slider, int(round(float(a["black_point"])))))
            if a.get("white_point") is not None:
                todo.append((win.white_point_slider, int(round(float(a["white_point"])))))
            if a.get("gamma") is not None:
                todo.append((win.gamma_slider, int(round(float(a["gamma"]) * 100))))
            if not todo:
                raise ToolError("Give black_point, white_point and/or gamma.")

            def do():
                for s, v in todo:
                    _set_value(s, v)
                return {"black_point": win.black_point_slider.value(),
                        "white_point": win.white_point_slider.value(),
                        "gamma": win.gamma_slider.value() / 100.0,
                        "max_value": win.black_point_slider.maximum()}
            self._paced(job, todo[0][0], "AI: levels", do)
        return self._with_status(self.action(start, "adjust_levels", is_async=True, timeout=60))

    def t_crop(self, a):
        if a.get("auto"):
            # crop first, as a separate step (a backup / check before auto_analyze_gel): same logic as
            # auto_analyze_gel's preparation, after making the bands dark on white
            if not self.gui(lambda: self.win._has_image()):
                raise ToolError("No image is loaded. Call open_image first.")
            pol = self.action(lambda: self._ensure_dark_bands("auto"), "fix_band_polarity", timeout=90)
            prep = self._auto_prepare({"expected_lanes": a.get("expected_lanes")}, force=True)
            size = self.gui(lambda: [self.win.image.width(), self.win.image.height()])
            return self._with_status({
                "status": "ok", "image_size": size, "prepared": prep, "polarity": (pol or {}).get("result"),
                "summary": ("Cropped automatically: " + "; ".join(c["why"] for c in prep.get("cropped", []))
                            if prep.get("cropped") else "Nothing to crop: the image already shows only the lanes.")
                           + " Check it with screenshot(target='image'), then call auto_analyze_gel(expected_lanes=...)."})
        missing = [k for k in ("x", "y", "width", "height") if a.get(k) is None]
        if missing:
            raise ToolError("crop needs x, y, width and height (image pixels), or auto=true.")
        x, y, w, h = (float(a[k]) for k in ("x", "y", "width", "height"))
        if w < 2 or h < 2:
            raise ToolError("width and height must be at least 2 px.")

        def start(job):
            win = self.win
            if not win._has_image():
                raise ToolError("No image is loaded.")
            img = win.image
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(float(img.width()), x + w), min(float(img.height()), y + h)
            if x1 - x0 < 2 or y1 - y0 < 2:
                raise ToolError("The crop rectangle is outside the image (%dx%d)." % (img.width(), img.height()))
            self.reveal(win.draw_crop_rect_button, "AI: crop")
            if not win.crop_rectangle_mode:
                win.draw_crop_rect_button.click()

            def apply():
                # the drag is only the visible gesture: screen->image rounding can move its corners by
                # 1-2 px depending on zoom, so the crop is set to the exact requested pixels (reproducible)
                win.crop_rectangle_coords = (int(round(x0)), int(round(y0)),
                                             int(round(x1)) - int(round(x0)), int(round(y1)) - int(round(y0)))
                win.apply_crop_button.click()
                im = win.image
                return {"cropped_to": [im.width(), im.height()]}
            self._drag(job, [(x0, y0), (x1, y1)], 500, Qt.LeftButton, Qt.KeyboardModifier.NoModifier,
                       after=apply)
        return self._with_status(self.action(start, "crop", is_async=True, timeout=90))

    def t_set_padding(self, a):
        def start(job):
            win = self.win
            if not win._has_image():
                raise ToolError("No image is loaded.")
            first = win.recommend_button if a.get("recommended") else win.left_padding_input

            def do():
                if a.get("recommended"):
                    win.recommended_values()
                for side in ("left", "right", "top", "bottom"):
                    if a.get(side) is not None:
                        getattr(win, side + "_padding_input").setText(str(int(a[side])))
                vals = {s: getattr(win, s + "_padding_input").text() for s in ("left", "right", "top", "bottom")}
                if a.get("apply", True):
                    win.finalize_image()
                im = win.image
                return {"padding": vals, "applied": bool(a.get("apply", True)),
                        "image": [im.width(), im.height()]}
            self._paced(job, first, "AI: padding", do)
        return self._with_status(self.action(start, "set_padding", is_async=True, timeout=90))

    def t_set_marker_preset(self, a):
        name = a.get("preset") or ""
        vals = self._parse_ladder_values(a.get("ladder_values"))
        if vals:
            got = self.action(lambda: self._apply_ladder_values(vals), "set_marker_preset")
            return self._with_status({"preset": "Custom", "values": got,
                                      "note": "Your ladder values are now used for MW labels (top to bottom)."})
        if not name:
            raise ToolError("Give preset (a ladder name) or ladder_values (the band sizes, top to bottom).")

        def start(job):
            cb = self.win.combo_box
            items = [cb.itemText(i) for i in range(cb.count())]
            match = [t for t in items if t.lower() == name.lower()] or \
                    [t for t in items if name.lower() in t.lower()]
            if not match:
                raise ToolError("No preset '%s'. Available: %s" % (name, items))

            def do():
                cb.setCurrentText(match[0])
                return {"preset": match[0],
                        "values": [str(v) for v in getattr(self.win, "marker_values", []) or []],
                        "top_labels": [str(v) for v in getattr(self.win, "top_label", []) or []]}
            self._paced(job, cb, "AI: preset", do)
        return self._with_status(self.action(start, "set_marker_preset", is_async=True))

    def t_place_markers(self, a):
        side = a.get("side")
        positions = [float(p) for p in a.get("positions") or []]
        labels = a.get("labels")
        win = self.win
        if side not in ("left", "right", "top"):
            raise ToolError("side must be left, right or top.")

        def prep():
            if not win._has_image():
                raise ToolError("No image is loaded.")
            img = win.image
            if side == "top":
                cy = a.get("y")
                if cy is None:
                    cy = getattr(win, "top_marker_shift_added", 0) if win.top_markers else img.height() * 0.03
                clicks = [(p, float(cy)) for p in positions]
            else:
                cx = a.get("x")
                if cx is None:
                    cur = getattr(win, side + "_marker_shift_added", 0)
                    cx = cur if getattr(win, side + "_markers") else (
                        img.width() * 0.03 if side == "left" else img.width() * 0.97)
                clicks = [(float(cx), p) for p in positions]
            if a.get("clear_existing"):
                win.reset_marker(side, "reset")
            getattr(win, "enable_%s_marker_mode" % side)()
            return clicks
        clicks = self.gui(prep)
        placed = []
        for (cx, cy) in clicks:
            r = self.t_viewer_click({"x": cx, "y": cy, "_auto_ok": True})
            if r.get("status") != "done":
                r["placed_so_far"] = placed
                return r
            placed.append([cx, cy])

        def finish():
            lst = getattr(win, side + "_markers")
            if labels:
                key_pos = positions
                for i, (pos, lab) in enumerate(list(lst)):
                    for j, p in enumerate(key_pos):
                        if j < len(labels) and abs(pos - p) < 1.0:
                            lst[i] = (pos, str(labels[j]))
            win._cancel_all_interaction_modes()
            win.update_live_view()
            axis = "y" if side != "top" else "x"
            return {"side": side, "markers": [{axis: _r(p), "label": l} for p, l in lst]}
        return self._with_status(self.action(finish, "place_markers"))

    def t_add_text(self, a):
        def run():
            win = self.win
            if not win._has_image():
                raise ToolError("No image is loaded.")
            col = QColor(a.get("color") or "#000000")
            if not col.isValid():
                raise ToolError("Invalid color '%s'." % a.get("color"))
            font = a.get("font") or win.custom_font_type_dropdown.currentText()
            size = int(a.get("font_size") or win.custom_font_size_spinbox.value())
            anchor = str(a.get("anchor") or "center").lower()
            if anchor not in ("center", "left", "right"):
                raise ToolError("anchor must be center, left or right.")
            win.custom_markers = getattr(win, "custom_markers", [])
            rec = [float(a["x"]), float(a["y"]), str(a["text"]), col, font, size,
                   bool(a.get("bold")), bool(a.get("italic"))]
            if anchor != "center":
                rec.append(anchor)      # the 9th element exists only for left/right anchors
            win.custom_markers.append(rec)
            win.save_state()            # AFTER the change (undo restores the entry below)
            win.is_modified = True
            win.update_live_view()
            self._point_at(a["x"], a["y"])
            return {"index": len(win.custom_markers) - 1, "font": font, "font_size": size,
                    "anchor": anchor}
        return self._with_status(self.action(run, "add_text"))

    def _table_settings_from_args(self, a, cells, keep_fmt=False, base=None):
        """Table settings (TableEditorDialog keys) from add_table / edit_table arguments.
        `base` = the existing table's settings (edit_table): unspecified options keep their
        values; keep_fmt keeps its bold/italic/underline cells."""
        st = dict(base) if base is not None else {}
        st["cells"] = cells
        for key, typ in (("font", str), ("font_size", int),
                         ("thickness", float), ("first_lane", int), ("auto_pad", bool)):
            if a.get(key) is not None:
                st[key] = typ(a[key])
        nr = len(cells); nc = max(len(r) for r in cells)

        def _idx(key, n):
            v = a.get(key) or []
            if not isinstance(v, list):
                raise ToolError("%s must be a list of 1-based numbers." % key)
            return {int(x) - 1 for x in v if 1 <= int(x) <= n}
        b_rows, b_cols = _idx("bold_rows", nr), _idx("bold_columns", nc)
        keep = keep_fmt and base is not None and base.get("fmt") is not None
        u_rows, i_rows = _idx("underline_rows", nr), _idx("italic_rows", nr)
        if a.get("bold_first_row"):
            b_rows.add(0)
        if a.get("bold_first_col"):
            b_cols.add(0)
        if keep:
            old = base.get("fmt") or []
            st["fmt"] = [[(old[r][c] if r < len(old) and c < len(old[r]) else "") for c in range(nc)]
                         for r in range(nr)]
        else:
            st["fmt"] = [[("b" if (a.get("bold") or r in b_rows or c in b_cols) else "")
                          + ("i" if (a.get("italic") or r in i_rows) else "")
                          + ("u" if r in u_rows else "")
                          for c in range(nc)] for r in range(nr)]
        spans = []
        for m in (a.get("merge") or []):
            try:
                spans.append([int(m["row"]) - 1, int(m["col"]) - 1,
                              int(m.get("rowspan", 1)), int(m.get("colspan", 1))])
            except Exception:
                raise ToolError("Each merge entry needs row and col (1-based) plus rowspan and/or "
                                "colspan, e.g. {\"row\": 1, \"col\": 2, \"colspan\": 3}.")
        if spans:
            st["spans"] = spans
        for key, dst in (("color", "text_color"), ("line_color", "color")):
            if a.get(key):
                c = QColor(str(a[key]))
                if not c.isValid():
                    raise ToolError("Invalid %s '%s'." % (key, a[key]))
                st[dst] = c.name()
        if a.get("align") is not None:
            if a["align"] not in ("left", "center", "right"):
                raise ToolError("align must be left, center or right.")
            st["align"] = a["align"]
        if a.get("outline") is not None:
            st["border"] = bool(a["outline"])
        if a.get("inner_lines") is not None:
            st["grid"] = bool(a["inner_lines"])
        if a.get("first_column_is_labels") is not None:
            st["label_col"] = bool(a["first_column_is_labels"])
        win = self.win
        n_lanes = len(getattr(win, "top_markers", []) or [])
        mode = a.get("column_widths_mode")
        if mode is None:
            mode = (base.get("width_mode") if base is not None else None) or \
                ("lanes" if n_lanes >= 2 else "fit")
        if mode not in ("fit", "equal", "lanes", "boxes") and not (mode == "keep" and base is not None
                                                          and a.get("column_widths_mode") is None):
            raise ToolError("column_widths_mode must be fit, equal, lanes or boxes.")
        note = None
        if mode == "lanes" and n_lanes < 2:
            mode = "fit"
            note = ("No top (lane) labels are placed, so the columns fit their text instead of "
                    "snapping to lanes. Place top labels first (place_markers side='top', or "
                    "auto_analyze_gel) to line the table up with the lanes.")
        if mode == "boxes" and not win._analysis_box_spans():
            mode = "fit"
            note = ("No densitometry lane boxes are on the image, so the columns fit their text "
                    "instead of snapping to the analysis boxes.")
        st["width_mode"] = mode

        def _sizes(key):
            v = a.get(key)
            if v is None:
                return None
            if not isinstance(v, list):
                raise ToolError("%s must be a list of numbers (null = automatic)." % key)
            return [None if x is None else float(x) for x in v]
        cw, rh = _sizes("column_widths"), _sizes("row_heights")
        if cw is not None:
            st["col_w"] = cw
        if rh is not None:
            st["row_h"] = rh
        if note:
            st["_note"] = note
        return st

    def t_add_table(self, a):
        def run():
            win = self.win
            if not win._has_image():
                raise ToolError("No image is loaded.")
            cells = a.get("cells")
            if (not isinstance(cells, list) or not cells
                    or not all(isinstance(r, list) for r in cells)):
                raise ToolError("cells must be a list of rows, each a list of strings, "
                                "e.g. [[\"IL-2\", \"-\", \"+\"], [\"AAT\", \"+\", \"-\"]].")
            if len(cells) > 60 or max(len(r) for r in cells) > 60:
                raise ToolError("A table can have at most 60 rows and 60 columns.")
            cells = [["" if c is None else str(c) for c in r] for r in cells]
            st = self._table_settings_from_args(a, cells)
            note = st.pop("_note", None)
            origin = None
            if a.get("x") is not None or a.get("y") is not None:
                origin = (a.get("x"), a.get("y"))
            info = win.add_table_from_settings(st, convert=bool(a.get("convert_to_items")),
                                               origin=origin)
            if note:
                info["note"] = note
            try:
                r = info.get("rect") or {}
                self._point_at(r.get("x", 0) + r.get("width", 0) / 2.0,
                               r.get("y", 0) + r.get("height", 0) / 2.0)
            except Exception:
                pass
            return info
        return self._with_status(self.action(run, "add_table"))

    def t_add_shape(self, a):
        typ = a.get("type")

        def run():
            win = self.win
            if not win._has_image():
                raise ToolError("No image is loaded.")
            col = QColor(a.get("color") or "#000000")
            if not col.isValid():
                raise ToolError("Invalid color '%s'." % a.get("color"))
            shape = {"type": typ, "color": col.name(), "thickness": float(a.get("thickness") or 2)}
            if typ in ("line", "arrow"):
                try:
                    shape["start"] = (float(a["x1"]), float(a["y1"]))
                    shape["end"] = (float(a["x2"]), float(a["y2"]))
                except KeyError:
                    raise ToolError("line/arrow needs x1, y1, x2, y2.")
                px, py = shape["end"]
            elif typ == "rectangle":
                try:
                    shape["rect"] = (float(a["x"]), float(a["y"]), float(a["width"]), float(a["height"]))
                except KeyError:
                    raise ToolError("rectangle needs x, y, width, height.")
                px, py = shape["rect"][0], shape["rect"][1]
            else:
                raise ToolError("type must be line, arrow or rectangle.")
            win.custom_shapes.append(shape)
            win.save_state()
            win.is_modified = True
            win.update_live_view()
            self._point_at(px, py)
            return {"index": len(win.custom_shapes) - 1}
        return self._with_status(self.action(run, "add_shape"))

    def _point_at(self, x, y):
        try:
            if self.overlays_on():
                c = self.cursor()
                if c is not None:
                    c.move_to(self.img_to_widget(x, y), ripple=True)
        except ToolError:
            pass

    def t_remove_custom_items(self, a):
        kind = a.get("kind")
        idx = sorted({int(i) for i in (a.get("indices") or [])}, reverse=True)

        def run():
            win = self.win
            win.save_state()
            removed = {"text": 0, "shape": 0}
            for k, attr in (("text", "custom_markers"), ("shape", "custom_shapes")):
                if kind not in (k, "all"):
                    continue
                lst = getattr(win, attr, [])
                if kind == "all" and not idx:
                    removed[k] = len(lst)
                    lst.clear()
                    continue
                for i in idx:
                    if 0 <= i < len(lst):
                        lst.pop(i)
                        removed[k] += 1
            win.is_modified = True
            win.update_live_view()
            return {"removed": removed, "remaining": {"text": len(win.custom_markers),
                                                      "shape": len(win.custom_shapes)}}
        return self._with_status(self.action(run, "remove_custom_items"))

    # ---- analysis -------------------------------------------------------------------
    def t_define_lane_regions(self, a):
        lanes = a.get("lanes") or []
        win = self.win
        if a.get("clear_existing"):
            def clear():
                win.save_state()
                win.multi_lane_definitions = []
                win.update_live_view()
            self.gui(clear)
        drawn = []
        for i, lane in enumerate(lanes):
            if not isinstance(lane, dict):
                raise ToolError("lane %d must be an object: {x, y, width, height} or {corners: [[x, y] x4]}." % i)
            if "corners" in lane:
                pts = lane["corners"]
                if len(pts) != 4:
                    raise ToolError("lane %d: corners needs 4 [x, y] points." % i)
                r = self.t_click_control({"control_id": "btn_define_quad", "_auto_ok": True,
                                          "_auto_answers": _REGION_ANSWERS})
                if r.get("status") != "done":
                    r["lanes_drawn"] = drawn
                    return r
                for (x, y) in pts:
                    r = self.t_viewer_click({"x": x, "y": y, "_auto_ok": True})
                    if r.get("status") != "done":
                        r["lanes_drawn"] = drawn
                        return r
            else:
                try:
                    x, y, w, h = (float(lane[k]) for k in ("x", "y", "width", "height"))
                except KeyError:
                    raise ToolError("lane %d needs x, y, width, height (or corners)." % i)
                r = self.t_click_control({"control_id": "btn_define_rec", "_auto_ok": True,
                                          "_auto_answers": _REGION_ANSWERS})
                if r.get("status") != "done":
                    r["lanes_drawn"] = drawn
                    return r
                r = self.t_viewer_drag({"points": [[x, y], [x + w, y + h]], "duration_ms": 350,
                                        "_auto_ok": True})
                if r.get("status") != "done":
                    r["lanes_drawn"] = drawn
                    return r
            drawn.append(i)

        def summary():
            win._cancel_all_interaction_modes()
            win.update_live_view()
            cfg = win.get_current_config()
            return {"lane_regions": [{"lane_id": d.get("id"), "type": d.get("type"),
                                      "points_image": _jsonable(d.get("points_image"))}
                                     for d in cfg.get("multi_lane_definitions", [])]}
        return self._with_status(self.action(summary, "define_lane_regions"))

    def t_analyze_lanes(self, a):
        btn = "btn_process_std" if a.get("as") == "standard" else "btn_analyze_sample"
        r = self.t_click_control({"control_id": btn})
        if r.get("status") == "done":
            r["note"] = "If no dialog opened, check status_bar / define regions first."
        return r

    def t_wait(self, a):
        ms = int(a.get("ms", 1000))
        t0 = time.time()
        deadline = t0 + ms / 1000.0
        busy_at_start = self._busy_with
        while time.time() < deadline:
            if self._inflight and all(j.event.is_set() for j in self._inflight.values()):
                break
            if busy_at_start and self._busy_with is None and not self._inflight:
                break                     # the long action another call started has finished
            time.sleep(0.1)
        bg = self._collect_background()
        res = {"waited_ms": int((time.time() - t0) * 1000), "finished": bg,
               "still_running": [{"job": j.jid, "action": j.name} for j in self._inflight.values()]}
        if self._busy_with:
            res["busy_with"] = self._busy_with
        try:
            res["windows"] = self.gui(self._windows_info, timeout=5)
        except ToolError:
            res["windows"] = "app busy"
        return res

    # ---- smart gel tools (v9.8.1) ----------------------------------------------------
    # High-level tools that do a whole job the way an expert would, so that even a small
    # local model can analyse a gel/blot correctly: understand the image first
    # (inspect_gel), fix band polarity, label the ladder with the app's own Auto Lane
    # analysis, run the Auto Gel wizard end-to-end, gate out noise bands, quantify with
    # standards, and combine a gel with a western blot. The app's own dialogs are driven by
    # a _Pilot, so the numbers come from exactly the same code a person would run.

    def _tilt_image(self):
        """What the tilt is measured on (GEL.estimate_rotation): the analysis region in COLOR
        when the image has color (stained bands -> chroma, see GEL.tilt_signal), else grey.
        Transparent corners are filled with the median color. GUI thread."""
        gray, _mv, (x0, y0) = self._analysis_region(None)[:3]
        try:
            win = self.win
            adj = win._get_fully_adjusted_image_for_analysis()
            a = win.qimage_to_numpy(adj) if adj is not None and not adj.isNull() else None
            if a is not None and a.ndim == 3 and a.shape[2] >= 3:
                h, w = gray.shape[:2]
                c = a[y0:y0 + h, x0:x0 + w]
                if c.shape[:2] == (h, w):
                    rgb = c[..., :3].astype(np.float64)
                    if c.shape[2] == 4:
                        clear = c[..., 3] == 0
                        if clear.any() and (~clear).any():
                            rgb[clear] = np.median(rgb[~clear], axis=0)
                    return rgb
        except Exception:
            pass
        return gray

    def _analysis_region(self, region=None):
        """(gray, max_val, (x0, y0), content_box, image_size) of the ANALYSIS image (what
        densitometry measures — inversion included), cropped to `region` or to the content
        inside the transparent padding. GUI thread."""
        win = self.win
        if not win._has_image():
            raise ToolError("No image is loaded. Call open_image(path=<image file>) first, or give "
                            "auto_analyze_gel the path: auto_analyze_gel(path=<image file>).")
        adj = win._get_fully_adjusted_image_for_analysis()
        if adj is None or adj.isNull():
            raise ToolError("Could not build the analysis image.")
        pil = win.convert_qimage_to_grayscale_pil(adj)
        if pil is None:
            raise ToolError("Could not convert the image to grayscale.")
        arr = np.asarray(pil, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=2)
        clear = None
        try:                                   # rotation corners are transparent: fill them with the
            if adj.hasAlphaChannel():          # image's own median so they read as plain background
                a4 = win.qimage_to_numpy(adj)  # (they used to look like a dark surround -> re-invert)
                if a4 is not None and a4.ndim == 3 and a4.shape[2] == 4 and a4.shape[:2] == arr.shape:
                    clear = a4[..., 3] == 0
                    if clear.any() and (~clear).any():
                        arr = arr.copy()
                        arr[clear] = float(np.median(arr[~clear]))
        except Exception:
            pass
        mode = getattr(pil, "mode", "L")
        max_val = 65535.0 if (mode.startswith("I") or arr.max() > 255) else 255.0
        H, W = arr.shape
        try:
            margins = win._measure_transparent_margins()
        except Exception:
            margins = (0, 0, 0, 0)
        cb = GEL.content_box(arr.shape, margins)
        if region:
            try:
                x, y = float(region["x"]), float(region["y"])
                w, h = float(region["width"]), float(region["height"])
            except (KeyError, TypeError, ValueError):
                raise ToolError("region needs x, y, width, height (image pixels).")
            x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
            x1, y1 = min(W, int(round(x + w))), min(H, int(round(y + h)))
        else:
            x0, y0, x1, y1 = cb
        if x1 - x0 < 8 or y1 - y0 < 8:
            raise ToolError("The region is too small or outside the image (%dx%d)." % (W, H))
        # transparent pixels of the returned region (corners left by straightening): read by the
        # slanted-edge trim, which treats them as surround
        self._analysis_clear = clear[y0:y1, x0:x1].copy() if (clear is not None and clear.any()) else None
        return arr[y0:y1, x0:x1].copy(), max_val, (x0, y0), cb, (W, H)

    def _image_key(self):
        def run():
            win = self.win
            img = win.image
            return (getattr(win, "_image_load_serial", 0), img.width() if img else 0,
                    img.height() if img else 0, bool(getattr(win, "main_image_is_inverted", False)),
                    len(getattr(win, "undo_stack", []) or []))
        return self.gui(run)

    def _ladder_count(self):
        def run():
            vals = [str(v).strip() for v in (getattr(self.win, "marker_values", []) or [])]
            return len([v for v in vals if v])
        return self.gui(run)

    def _inspect(self, a, remember_lanes=False):
        """Read the gel. With remember_lanes=True a call WITHOUT expected_lanes re-uses the
        lane count the user gave earlier for this same image and gel region, so that lane
        numbers stay the same across tools (inspect_gel(expected_lanes=10) followed, after
        some edit, by label_mw_ladder(lane=7) must still mean the 7th of 10 lanes)."""
        region = a.get("region")
        snr = float(a.get("min_snr") or GEL.DEFAULT_SNR_MIN)
        rel = float(a.get("min_relative_intensity") if a.get("min_relative_intensity") is not None
                    else GEL.DEFAULT_REL_MIN)
        gray, max_val, origin, cb, size = self.gui(lambda: self._analysis_region(region), timeout=60)
        ladder_n = a.get("ladder_bands") or self._ladder_count() or None
        expected = a.get("expected_lanes")
        memo_key = (self.gui(lambda: getattr(self.win, "_image_load_serial", 0)),
                    gray.shape[1], gray.shape[0], json.dumps(region, sort_keys=True, default=str))
        if expected:
            self._expected_lanes_memo = (memo_key, int(expected))
        elif remember_lanes:
            memo = getattr(self, "_expected_lanes_memo", None)
            if memo and memo[0] == memo_key:
                expected = memo[1]
        res = GEL.analyze(gray, max_val, origin=origin, gel_type=a.get("gel_type") or "auto",
                          expected_lanes=expected, ladder_count=ladder_n,
                          snr_min=snr, rel_min=rel)
        res["expected_lanes_used"] = int(expected) if expected else None
        res["image_size"] = {"width": size[0], "height": size[1]}
        res["content_box"] = {"x": cb[0], "y": cb[1], "width": cb[2] - cb[0], "height": cb[3] - cb[1]}
        reg = res["region"]
        res["suggested_lane_regions"] = [
            {"x": ln["x0"], "y": reg["y"], "width": max(2, ln["x1"] - ln["x0"]), "height": reg["height"]}
            for ln in res["lanes"]]
        self._last_inspection = {"key": self._image_key(), "region": region, "result": res}
        return res

    def _cached_inspection(self, a=None):
        a = a or {}
        c = getattr(self, "_last_inspection", None)
        if (c and c.get("key") == self._image_key() and c.get("region") == a.get("region")
                and not a.get("expected_lanes")):
            return c["result"]
        return self._inspect(a, remember_lanes=True)

    def t_inspect_gel(self, a):
        res = self._inspect(a)
        gel_type = (a.get("gel_type") or "auto").lower()
        pol = res["polarity"]["polarity"]
        advice, questions = [], []
        if pol == "light_bands":
            advice.append("Bands are LIGHT on a dark background (typical of DNA/RNA gels with "
                          "EtBr/SYBR, stain-free and fluorescent gels, and raw chemiluminescence). "
                          "Densitometry needs WHITE lanes with BLACK bands: call fix_band_polarity "
                          "first (the analysis tools also do this automatically).")
        elif pol == "ambiguous":
            questions.append("I can't tell whether the bands are dark or light. Are the bands "
                             "darker than the background (e.g. Coomassie) or brighter (e.g. "
                             "ethidium-bromide DNA gel / fluorescent blot)?")
        else:
            advice.append("Bands are dark on a light background — correct polarity for analysis.")
        tilt = None
        try:
            if not a.get("region"):
                tilt = GEL.estimate_rotation(self.gui(self._tilt_image, timeout=60))
                res["tilt_deg"] = tilt["angle_deg"]
        except Exception:
            tilt = None
        if tilt and abs(tilt["angle_deg"]) >= 0.5 and tilt.get("confidence", 1.0) >= 1.05:
            advice.append("The gel is tilted by about %+.2f° (bands and gel edges are not level). "
                          "Call image_operation(operation='straighten') BEFORE cropping and "
                          "labelling, then inspect_gel again: lanes and bands are measured along "
                          "the image axes." % tilt["angle_deg"])
        if gel_type in ("dna", "rna", "agarose") and pol == "dark_bands":
            advice.append("DNA/RNA gel already shows dark bands on white — it has already been "
                          "inverted; do NOT invert again.")
        W = res["image_size"]["width"]
        lad = res["ladder_lanes"]
        if lad:
            for n in lad:
                ln = res["lanes"][n - 1]
                side = "left" if ln["center_x"] < res["region"]["x"] + res["region"]["width"] / 2.0 else "right"
                advice.append("Lane %d looks like the molecular-weight ladder (%d bands). Label it with "
                              "label_mw_ladder(lane=%d, side='%s', preset=...)." % (n, ln["n_bands"], n, side))
            lc = self._ladder_count()
            if lc and any(abs(res["lanes"][n - 1]["n_bands"] - lc) > 1 for n in lad):
                questions.append("The ladder lane shows %s bands but the selected marker preset has %d "
                                 "labels. Which ladder (marker preset) was loaded on this gel?"
                                 % ("/".join(str(res["lanes"][n - 1]["n_bands"]) for n in lad), lc))
        else:
            questions.append("I could not identify a molecular-weight ladder lane. Which lane number "
                             "(1-%d, left to right) is the ladder, and which ladder/marker preset was "
                             "used? (Answer 'none' if there is no ladder.)" % res["n_lanes"])
        for c in res["standard_series_candidates"]:
            if c["confidence"] < 0.5:
                continue
            questions.append(
                "Lanes %s have a band at the same position (y≈%d) and of similar size, but with "
                "different intensities (%s× relative to the weakest; %s). This looks like a "
                "dilution series of a standard. Are these standards with known amounts? If yes, "
                "tell me the amount loaded in each of these lanes (e.g. ng or µg) and I will "
                "quantify the other samples against them with quantify_with_standards."
                % (", ".join(str(x) for x in c["lanes"]), c["y"],
                   ":".join(str(r) for r in c["ratio_to_weakest"]), c["trend"]))
            break
        if res.get("lane_count_estimated"):
            questions.insert(0, "Lane detection was uncertain, so I estimated %d lanes from the "
                                "lane spacing. Is that right (counting ladder lanes)? If not, tell me "
                                "the number and I will use expected_lanes=<number>."
                             % res["lane_count_estimated"])
        if res.get("lane_warning"):
            questions.insert(0, "I found %d lanes but the %s, so some lanes may be split or merged. "
                                "How many lanes does this gel have (counting ladder lanes)? I will "
                                "re-run with expected_lanes=<that number>."
                             % (res["n_lanes"], res["lane_warning"]))
        if not a.get("expected_lanes") and not res.get("lane_count_estimated") and not res.get("lane_warning"):
            questions.append("I found %d lanes (counting ladder lanes). Is that the right number? "
                             "(If not, tell me and I will use expected_lanes=<number>.)" % res["n_lanes"])
        empty = [ln["lane"] for ln in res["lanes"] if ln["role_guess"] == "empty"]
        if empty:
            advice.append("Lane(s) %s contain no band above the noise floor (empty or blank lanes)."
                          % ", ".join(str(e) for e in empty))
        res["advice"] = advice
        res["questions_for_user"] = questions
        # One concrete call for small models to make next.
        # auto_analyze_gel straightens, crops to the gel, fixes polarity and asks for the lane
        # count itself, so it is always a safe next call ("analyze this gel").
        nxt = {"tool": "auto_analyze_gel", "arguments": {"densitometry": True}}
        if a.get("expected_lanes"):
            nxt["arguments"]["expected_lanes"] = int(a["expected_lanes"])
        res["recommended_next_call"] = nxt
        bits = ["%d lanes (%s)." % (res["n_lanes"], res["lane_detection"])]
        bits.append({"dark_bands": "Bands are DARK on a LIGHT background: correct for analysis, do not invert.",
                     "light_bands": "Bands are LIGHT on a DARK background: auto_analyze_gel / label_mw_ladder invert it for you (or call fix_band_polarity).",
                     "ambiguous": "Band polarity is unclear."}[pol])
        bits.append("Ladder lane(s): %s." % (", ".join(map(str, lad)) if lad else "not found"))
        bits.append("Bands per lane: %s." % ", ".join("L%d=%d" % (ln["lane"], ln["n_bands"]) for ln in res["lanes"]))
        if questions:
            bits.append("ASK THE USER: " + " | ".join(questions))
        bits.append("NEXT CALL: %s(%s)." % (nxt["tool"], ", ".join("%s=%s" % kv for kv in nxt["arguments"].items())))
        res = dict([("summary", " ".join(bits))] + list(res.items()))
        res["next_steps"] = [
            "1. If questions_for_user is not empty, ASK THE USER those questions before quantifying.",
            "2. auto_analyze_gel(densitometry=true): straightens, crops to the gel, fixes polarity, finds "
            "lanes, labels the ladder and measures every band (label_mw_ladder only for MW labels).",
            "3. If the user uses their own ladder, pass ladder_values=[sizes, top to bottom].",
            "4. quantify_with_standards if the user confirms standards and gives their amounts.",
            "5. screenshot(target='image') to check, then save_image / export_pptx.",
        ]
        return res

    # ...................................................................... polarity
    def _region_polarity(self, gray, max_val):
        """band_polarity of the analysis region; a stained color gel cropped to its lanes
        (mostly bands) is read from its color, as when the image is opened."""
        pol = GEL.band_polarity(gray, max_val)
        if pol.get("polarity") == "light_bands":
            try:
                win = self.win
                if win._overlay_layers_live():
                    return pol          # several images: as before (no composite built here)
                q = win._get_fully_adjusted_image_for_analysis()
                arr = win.qimage_to_numpy(q) if q is not None and not q.isNull() else None
                if arr is not None and arr.ndim == 3 and arr.shape[2] >= 3 and win._color_says_dark_bands(arr):
                    pol = dict(pol, polarity="dark_bands",
                               reason="stained color gel: the colored bands are darker than the pale background")
            except Exception:
                pass
        return pol

    def _ensure_dark_bands(self, mode="auto"):
        """Make the analysis image show DARK bands on a LIGHT background (white lanes,
        black bands). GUI thread. Returns a report dict."""
        win = self.win
        gray, max_val, origin, cb, size = self._analysis_region(None)
        before = self._region_polarity(gray, max_val)
        rep = {"before": before["polarity"], "background_level": before["background_level"],
               "inverted": False}
        do = (mode == "invert") or (mode == "auto" and before["polarity"] == "light_bands")
        if do:
            cbx = getattr(win, "adjustment_context_combo", None)
            if cbx is not None and cbx.currentText() != "Main Image":
                cbx.setCurrentText("Main Image")
            win.invert_image()
            gray, max_val, *_ = self._analysis_region(None)
            rep["inverted"] = True
            rep["after"] = self._region_polarity(gray, max_val)["polarity"]
        else:
            rep["after"] = before["polarity"]
        # The densitometry engine must then read the image as-is (dark band = signal).
        try:
            s = getattr(win, "peak_dialog_settings", None)
            if isinstance(s, dict) and s.get("is_inverted"):
                s["is_inverted"] = False
                rep["densitometry_is_inverted_reset"] = True
        except Exception:
            pass
        if rep["after"] == "light_bands":
            rep["warning"] = "Bands are still light on dark. Check the image (screenshot)."
        return rep

    def t_fix_band_polarity(self, a):
        mode = a.get("mode") or "auto"
        if mode not in ("auto", "invert", "check"):
            raise ToolError("mode must be auto, invert or check.")

        def run():
            if mode == "check":
                gray, mv, *_ = self._analysis_region(None)
                return {"polarity": self._region_polarity(gray, mv)}
            return self._ensure_dark_bands(mode)
        res = self._with_status(self.action(run, "fix_band_polarity", timeout=90))
        res["rule"] = ("Analysis needs white lanes with black bands. DNA/RNA (EtBr/SYBR), stain-free, "
                       "fluorescent and raw chemiluminescence images are light-on-dark and must be "
                       "inverted; Coomassie/silver gels and exported blot images usually are not.")
        return res

    # ...................................................................... dialog pilot
    def _start_pilot(self, handlers, timeout_s=600):
        p = _Pilot(self, handlers, timeout_s)
        p.start()
        return p

    def _stop_pilots(self):
        def run():
            for p in list(self._pilots):
                p.stop()
        try:
            self.gui(run, timeout=5)
        except ToolError:
            pass

    def _true_peaks(self, dlg, snr_min, rel_min, min_width, is_ladder, abs_floor=0.0):
        """Peaks of the dialog's CURRENT lane that are real bands. Returns (kept, heights)."""
        peaks = np.asarray(dlg.peaks if dlg.peaks is not None else [], dtype=int)
        prof = getattr(dlg, "profile_original_inverted", None)
        if prof is None or len(peaks) == 0 or len(prof) < 8:
            return [int(p) for p in peaks], {}
        prof = np.asarray(prof, dtype=float)
        try:
            arr = np.asarray(dlg.intensity_array_original_range, dtype=float)
            sig2 = arr if dlg.is_inverted else float(dlg.original_max_value) - arr
            raw = sig2.sum(axis=1) if sig2.ndim == 2 else sig2
            raw = _median3(raw)
            sigma = GEL.robust_noise_sigma(raw)
        except Exception:
            sigma = GEL.robust_noise_sigma(prof)
        net = prof - GEL.baseline(prof, max(15, int(len(prof) * 0.12)))
        # Slow background wander (smears, uneven staining) is invisible to the first-difference
        # estimate; the robust spread of the baseline-subtracted trace catches it.
        sigma = max(sigma, GEL.background_sigma(net))
        peaks = peaks[(peaks >= 0) & (peaks < len(prof))]
        # The dialog stores band POSITIONS (apex / centroid / FWHM midpoint ...), which need
        # not sit exactly on the trace's local maximum; measure each band at its apex.
        rad = max(2, int(len(prof) * 0.006))
        apex = np.array([int(max(0, p - rad) + np.argmax(net[max(0, p - rad):p + rad + 1]))
                         for p in peaks], dtype=int) if len(peaks) else peaks
        h = net[apex] if len(apex) else np.array([])
        try:
            import warnings
            from scipy.signal import peak_widths
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = peak_widths(net, apex, rel_height=0.5)[0]
        except Exception:
            w = np.full(len(peaks), 99.0)
        ok = (h >= snr_min * sigma) & (w >= min_width)
        if not is_ladder and ok.any():
            ok &= h >= rel_min * float(h[ok].max())
            ok &= h >= abs_floor
        return [int(p) for p in peaks[ok]], {int(p): float(v) for p, v in zip(peaks, h)}

    # Min Prominence values tried by _tune_prominence: exact slider positions (the dialog's
    # slider works in 0.001 steps), log-spaced from very permissive to very strict.
    _PROMINENCE_GRID = (0.002, 0.003, 0.005, 0.008, 0.012, 0.018, 0.025, 0.035, 0.05,
                        0.07, 0.10, 0.14, 0.20, 0.28)

    def _tune_prominence(self, dlg, snr, rel, mw, floor):
        """IMPORTANT SETTINGS FIRST: choose the dialog's Min Prominence (one gel-wide value --
        the dialog shares it between lanes) so that the detector ITSELF finds the real bands,
        instead of detecting with whatever was set and then deleting / adding peaks by hand.

        Every candidate value is scored over all lanes:
          noise  = detected peaks that are not real bands (would need deleting),
          missed = real bands a lane shows at its most permissive setting but not here
                   (for a ladder lane: preset values without a band),
          extra  = ladder bands beyond the preset's count.
        cost = noise + 2*missed + extra; ties go to the value closest to the current one.
        The winner is set on the slider (visible to the user) and every lane re-detected.
        Returns a report dict."""
        lanes = list(getattr(dlg, "lanes_data", []) or [])
        if not lanes or not hasattr(dlg, "peak_prominence_factor"):
            return {"tuned": False, "reason": "no lanes"}
        ladders = getattr(dlg, "mwm_lane_ids", set()) or set()
        orig = float(dlg.peak_prominence_factor)
        cands = sorted(set([round(orig, 3)] + list(self._PROMINENCE_GRID)))
        per = {}                                   # p -> {lane: (n_detected, n_true)}
        for p in cands:
            per[p] = {}
            for lane in lanes:
                lid = lane["id"]
                try:
                    dlg._load_lane_state(lid)
                    dlg.peak_prominence_factor = p
                    dlg.detect_peaks()
                    is_lad = lid in ladders
                    keep, _h = self._true_peaks(dlg, snr, rel, mw, is_lad, 0.0 if is_lad else floor)
                    per[p][lid] = (int(len(dlg.peaks)), int(len(keep)))
                except Exception:
                    per[p][lid] = None
        best_true = {}
        for lane in lanes:
            lid = lane["id"]
            vals = [per[p][lid][1] for p in cands if per[p].get(lid)]
            best_true[lid] = max(vals) if vals else 0
        n_lab = {lid: len([v for v in (getattr(dlg, "lane_mw_labels", {}) or {}).get(lid, [])])
                 for lid in ladders}

        def cost(p):
            c = 0.0
            for lane in lanes:
                lid = lane["id"]
                r = per[p].get(lid)
                if r is None:
                    c += 1000.0
                    continue
                det, tru = r
                noise = max(0, det - tru)
                if lid in ladders and n_lab.get(lid):
                    missed = max(0, min(n_lab[lid], best_true[lid]) - tru)
                    extra = max(0, tru - n_lab[lid])
                else:
                    missed = max(0, best_true[lid] - tru)
                    extra = 0
                c += noise + 2.0 * missed + extra
            return c

        scored = sorted(cands, key=lambda p: (cost(p), abs(math.log(max(p, 1e-4) / max(orig, 1e-4)))))
        best = scored[0]
        report = {"tuned": True, "setting": "Min Prominence", "from": round(orig, 3),
                  "to": round(best, 3), "cost_before": cost(round(orig, 3)), "cost_after": cost(best)}
        # Apply the winner to every lane (shared setting) and show it on the slider.
        for lane in lanes:
            try:
                dlg._load_lane_state(lane["id"])
                dlg.peak_prominence_factor = best
                dlg.detect_peaks()
                dlg._save_current_lane_state()
            except Exception:
                pass
        return report

    def _clean_peak_dialog(self, dlg, opts):
        """Noise gate + ladder-count check on every lane of an open PeakAreaDialog, using the
        dialog's own profiles. Removed peaks are deleted the same way the dialog's
        'Delete Peak' button does it, so areas/regions stay consistent."""
        snr = float(opts.get("snr_min", GEL.DEFAULT_SNR_MIN))
        rel = float(opts.get("rel_min", GEL.DEFAULT_REL_MIN))
        mw = float(opts.get("min_width", GEL.DEFAULT_MIN_WIDTH))
        report = []
        try:
            cur = dlg.current_lane_id
            dlg._save_current_lane_state()
        except Exception:
            cur = None
        # Gel-wide floor: a sample band must reach rel_min of the strongest SAMPLE band on the
        # gel, so a nearly empty lane cannot promote its own background ripples to "bands".
        gel_max = 0.0
        ladders = getattr(dlg, "mwm_lane_ids", set()) or set()
        for lane in list(getattr(dlg, "lanes_data", [])):
            if lane["id"] in ladders:
                continue
            try:
                dlg._load_lane_state(lane["id"])
                _k, _h = self._true_peaks(dlg, snr, 0.0, mw, False)
                if _k:
                    gel_max = max(gel_max, max(_h.get(p, 0.0) for p in _k))
            except Exception:
                pass
        floor = rel * gel_max if len(dlg.lanes_data) > 1 else 0.0
        _ambiguous_ladders, _ladder_refs, _short_ladders = [], [], []
        _complete_ladders = []
        # 1) Use the dialog's IMPORTANT SETTINGS (Min Prominence) to fit the bands; only what
        #    the slider cannot fix is corrected peak-by-peak below.
        if opts.get("tune_settings", True):
            try:
                rep_t = self._tune_prominence(dlg, snr, rel, mw, floor)
                report.append({"important_settings": rep_t})
            except Exception as e:  # noqa: BLE001
                report.append({"important_settings": {"tuned": False,
                                                      "error": "%s: %s" % (type(e).__name__, e)}})
        for lane in list(getattr(dlg, "lanes_data", [])):
            lid = lane["id"]
            try:
                dlg._load_lane_state(lid)
                is_ladder = lid in (getattr(dlg, "mwm_lane_ids", set()) or set())
                labels = [str(v) for v in (getattr(dlg, "lane_mw_labels", {}) or {}).get(lid, [])] \
                    if is_ladder else []
                orig_prom = dlg.peak_prominence_factor
                info = {"lane": lid, "ladder": is_ladder, "detected": int(len(dlg.peaks))}
                keep, heights = self._true_peaks(dlg, snr, rel, mw, is_ladder, floor)
                prom_changed = False
                if is_ladder and labels and opts.get("fix_ladder", True):
                    n_lab = len(labels)
                    if len(keep) < n_lab:
                        for f in (0.6, 0.35, 0.2, 0.1):
                            dlg.peak_prominence_factor = max(0.002, float(orig_prom) * f)
                            dlg.detect_peaks()
                            prom_changed = True
                            keep, heights = self._true_peaks(dlg, snr, rel, mw, True)
                            if len(keep) >= n_lab:
                                break
                    info["ladder_labels"] = n_lab
                    info["ladder_bands_found"] = len(keep)
                    if len(keep) > n_lab:
                        _all_found = list(keep)
                        keep, how = GEL.choose_ladder_bands(keep, heights, labels)
                        info["ladder_band_choice"] = how
                        info["needs_user_check"] = True
                        _ambiguous_ladders.append((lid, _all_found, n_lab, info))
                        info["warning"] = (
                            "The ladder lane shows %d bands but the preset has %d values. Labels were "
                            "put on the %d bands that %s. ASK THE USER to confirm the ladder (preset) "
                            "and the labels on the screenshot; re-run with review=true or another "
                            "preset if wrong." % (info["ladder_bands_found"], n_lab, n_lab, how))
                    elif len(keep) < n_lab:
                        _short_ladders.append((lid, sorted(int(p_) for p_ in keep), list(labels), info))
                        info["needs_user_check"] = True
                        info["warning"] = (
                            "Only %d ladder bands found but the preset has %d values: labels are "
                            "assigned top→bottom, so the lowest values may be missing or shifted. "
                            "ASK THE USER which ladder was used / check the screenshot."
                            % (len(keep), n_lab))
                current = [int(p) for p in dlg.peaks]
                new = sorted(int(p) for p in keep)
                if new != current:
                    dlg._carry_regions = dlg._snapshot_regions_by_peak()
                    dlg.peaks = np.array(new, dtype=int)
                    dlg._recalculate_all_regions()
                    dlg.regions_are_manual = True
                    info["removed_as_noise"] = len([p for p in current if p not in new])
                if prom_changed:
                    dlg.peak_prominence_factor = orig_prom
                    dlg.regions_are_manual = True
                info["bands"] = len(new)
                if is_ladder and labels and info.get("ladder_bands_found") == len(labels) \
                        and len(new) == len(labels):
                    _ladder_refs.append(list(new))
                    _complete_ladders.append((list(new), info, bool(prom_changed)))
                dlg._save_current_lane_state()
                report.append(info)
            except Exception as e:  # noqa: BLE001
                report.append({"lane": lid, "error": "%s: %s" % (type(e).__name__, e)})
        # Two ladders that reached their label count only at a lowered threshold must still
        # line up band for band; if they do not, faint noise was probably taken for bands.
        try:
            if len(_complete_ladders) == 2 and any(c_[2] for c_ in _complete_ladders):
                (pa, ia, _), (pb, ib, _) = _complete_ladders
                ya, yb = np.array(sorted(pa), float), np.array(sorted(pb), float)
                if len(ya) == len(yb) >= 4:
                    co = np.polyfit(ya, yb, 2 if len(ya) >= 6 else 1)
                    rms = float(np.sqrt(np.mean((np.polyval(co, ya) - yb) ** 2)))
                    span = float(max(np.ptp(ya), np.ptp(yb), 1.0))
                    if rms > 0.03 * span:
                        for info_ in (ia, ib):
                            info_["needs_user_check"] = True
                            info_["ladders_disagree_rms_px"] = round(rms, 1)
                            info_["warning"] = (
                                "Faint ladder bands were added to reach the %d preset values, but "
                                "the two ladders do not line up (rms %.0f px): some of these bands "
                                "are probably noise or the top of the ladder is not on the image. "
                                "ASK THE USER to check the ladder labels on the screenshot, or give "
                                "ladder_values for only the bands that are visible."
                                % (len(ya), rms))
        except Exception:
            pass
        # A ladder with FEWER bands than labels (faint bands missed): choose which labels the
        # found bands carry (missing ones left blank) instead of sliding them top->bottom.
        _joint = {}
        if len(_short_ladders) == 2 and not [r for r in _ladder_refs]:
            (la, fa, laba, _ia), (lb, fb, labb, _ib) = _short_ladders
            if [str(v) for v in laba] == [str(v) for v in labb]:
                try:
                    ja, jb, _sc = GEL.choose_two_ladder_labels(fa, fb, laba)
                    if ja and jb:
                        _joint = {la: ja, lb: jb}
                except Exception:
                    _joint = {}
        for lid, found, labels_, info in _short_ladders:
            if lid in _joint:
                chosen, how = _joint[lid], "labels agreeing between the two ladders of this gel"
                dlg.lane_mw_labels[lid] = [str(v) for v in chosen]
                info["ladder_label_choice"] = how
                info["labels_used"] = [str(v) for v in chosen]
                info["labels_missing"] = [str(v) for v in labels_ if str(v) not in [str(c_) for c_ in chosen]]
                info["warning"] = (
                    "Only %d ladder bands found but the preset has %d values. Labels %s were put on "
                    "the found bands (%s); %s were not found. Check the labels on the screenshot."
                    % (len(found), len(labels_), ", ".join(info["labels_used"]), how,
                       ", ".join(info["labels_missing"]) or "none"))
                continue
            try:
                ref = None
                full = [r for r in _ladder_refs if len(r) == len(labels_)]
                if full:
                    ref = {str(l_).strip(): y_ for l_, y_ in zip(labels_, sorted(full[0]))}
                chosen, how = GEL.choose_ladder_labels(found, labels_, reference=ref)
                if not chosen:
                    continue
                dlg.lane_mw_labels[lid] = [str(v) for v in chosen]
                info["ladder_label_choice"] = how
                info["labels_used"] = [str(v) for v in chosen]
                info["labels_missing"] = [str(v) for v in labels_ if str(v) not in [str(c_) for c_ in chosen]]
                info["warning"] = (
                    "Only %d ladder bands found but the preset has %d values. Labels %s were put on "
                    "the found bands (%s); %s were not found. Check the labels on the screenshot."
                    % (len(found), len(labels_), ", ".join(info["labels_used"]), how,
                       ", ".join(info["labels_missing"]) or "none"))
            except Exception as e:  # noqa: BLE001
                info["label_choice_error"] = "%s: %s" % (type(e).__name__, e)
        # Two ladders on one gel: a ladder that showed more bands than labels takes the bands
        # that line up with a ladder whose count matched its labels exactly.
        for lid, found, n_lab, info in _ambiguous_ladders:
            refs = [r for r in _ladder_refs if len(r) == n_lab]
            if not refs:
                continue
            try:
                chosen, rms = GEL.choose_ladder_bands_by_reference(found, refs[0])
                if not chosen:
                    continue
                # a band that breaks the pattern of the others (a speck taken for a missed
                # faint band): put it right, or leave that label off
                try:
                    _checked, _chg = GEL.check_ladder_against_reference(chosen, refs[0], found)
                except Exception:
                    _checked, _chg = chosen, []
                if _chg:
                    _labs = list(dlg.lane_mw_labels.get(lid) or [])
                    if len(_labs) == len(_checked):
                        keep_l = [str(l_) for l_, v_ in zip(_labs, _checked) if v_ is not None]
                        miss_l = [str(l_) for l_, v_ in zip(_labs, _checked) if v_ is None]
                        if miss_l:
                            dlg.lane_mw_labels[lid] = keep_l
                            info["labels_missing"] = miss_l
                        info["labels_corrected"] = [
                            {"label": str(_labs[i_]), "from_px": int(o_), "to_px": (None if n_ is None else int(n_))}
                            for i_, o_, n_ in _chg]
                        chosen = [v_ for v_ in _checked if v_ is not None]
                dlg._load_lane_state(lid)
                current = sorted(int(p) for p in dlg.peaks)
                info["ladder_band_choice"] = ("bands matching the other ladder on this gel "
                                              "(rms %.1f px)" % rms)
                info["warning"] = (
                    "The ladder lane shows %d bands but the preset has %d values. Labels were put "
                    "on the %d bands that line up with the other ladder of this gel (rms %.1f px). "
                    "Check the labels on the screenshot." % (len(found), n_lab, len(chosen), rms))
                if info.get("labels_missing"):
                    info["warning"] += (" Label(s) %s left off: no band at the place the other "
                                        "bands predict." % ", ".join(info["labels_missing"]))
                if sorted(chosen) != current:
                    dlg._carry_regions = dlg._snapshot_regions_by_peak()
                    dlg.peaks = np.array(sorted(chosen), dtype=int)
                    dlg._recalculate_all_regions()
                    dlg.regions_are_manual = True
                    info["removed_as_noise"] = len([p for p in found if p not in chosen])
                dlg._save_current_lane_state()
            except Exception as e:  # noqa: BLE001
                info["cross_ladder_error"] = "%s: %s" % (type(e).__name__, e)
        try:
            if cur is not None:
                dlg._load_lane_state(cur)
            if hasattr(dlg, "_update_gui_controls_from_loaded_state"):
                dlg._update_gui_controls_from_loaded_state()   # show the tuned slider value
            dlg.update_plot()
            if hasattr(dlg, "_update_quality_readout"):
                dlg._update_quality_readout()
        except Exception:
            pass
        return report

    def _peak_dialog_handler(self, pilot, opts):
        PAD = _app_global(self.win, "PeakAreaDialog")

        def match(w):
            return PAD is not None and isinstance(w, PAD)

        def handle(dlg):
            if opts.get("clean", True):
                pilot.report.setdefault("band_cleanup", []).extend(self._clean_peak_dialog(dlg, opts))
            if opts.get("review"):
                pilot.report["review_dialog"] = self._wid(dlg)
                return "release"         # leave it open for the AI / user to check and press OK
            dlg.accept_and_close()
            pilot.report["densitometry_dialog"] = "accepted"
            return None
        return match, handle

    # ...................................................................... ladder (Auto Lane)
    def _lane_from_args(self, a, insp):
        """Image-px (x0, x1) of the ladder lane from lane number / x0,x1 / inspection."""
        if a.get("x0") is not None and a.get("x1") is not None:
            return float(a["x0"]), float(a["x1"]), None
        lanes = insp["lanes"]
        n = a.get("lane")
        if n is None:
            if not insp["ladder_lanes"]:
                raise ToolError("No ladder lane could be identified automatically. Ask the user which "
                                "lane is the ladder and pass lane=<number> (see inspect_gel lanes).")
            n = insp["ladder_lanes"][0]
        n = int(n)
        if not 1 <= n <= len(lanes):
            raise ToolError("lane must be 1..%d (from inspect_gel)." % len(lanes))
        ln = lanes[n - 1]
        return float(ln["x0"]), float(ln["x1"]), n

    @staticmethod
    def _parse_ladder_values(v):
        """User ladder values -> list of numbers, largest first. Accepts a list or a text such as
        '180, 130, 95 kDa'. Raises ToolError with a plain explanation otherwise."""
        if v is None:
            return None
        parts = re.split(r"[,;\s]+", v.strip().strip("[]()")) if isinstance(v, str) else list(v)
        vals = []
        for p_ in parts:
            t = re.sub(r"(?i)\s*(kda|kd|bp|kb|nt|da)$", "", str(p_).strip())
            if not t:
                continue
            try:
                f = float(t)
            except ValueError:
                raise ToolError("ladder_values must be numbers, e.g. [180, 130, 95, 72, 55]; got '%s'." % p_)
            vals.append(int(f) if f == int(f) else f)
        if len(vals) < 3:
            raise ToolError("ladder_values needs at least 3 numbers (the sizes of the ladder bands, "
                            "top to bottom), e.g. [180, 130, 95, 72, 55, 43, 34, 26, 17, 10].")
        return sorted(vals, reverse=True)

    def _apply_ladder_values(self, vals):
        """Use the user's own ladder: preset 'Custom' with these values (GUI thread), exactly as a
        user would type them into the MW values box and press Update labels."""
        win = self.win
        cb = win.combo_box
        if cb.findText("Custom") >= 0 and cb.currentText() != "Custom":
            cb.setCurrentText("Custom")
        box = getattr(win, "marker_values_textbox", None)
        if box is not None:
            self.reveal(box, "AI: ladder values")
            box.setEnabled(True)
            box.setText(", ".join(str(v) for v in vals))
        win.update_all_labels()
        return [str(v) for v in getattr(win, "marker_values", vals)]

    def _apply_preset(self, preset, strict=False):
        """Select a ladder preset by (partial / word) match. Unknown names keep the current
        preset (small models invent names) unless strict."""
        cb = self.win.combo_box
        items = [cb.itemText(i) for i in range(cb.count())]
        want = str(preset or "").strip().lower()
        m = [t for t in items if t.lower() == want] or [t for t in items if want and want in t.lower()]
        if not m and want:
            words = [w for w in re.split(r"[^a-z0-9]+", want) if len(w) > 2]
            scored = sorted(((sum(w in t.lower() for w in words), t) for t in items), reverse=True)
            if scored and scored[0][0] >= max(1, len(words) // 2 + (1 if len(words) > 2 else 0)):
                m = [scored[0][1]]
        if not m:
            if strict:
                raise ToolError("No marker preset '%s'. Available: %s" % (preset, items))
            self._preset_warning = ("No ladder preset called '%s'; kept '%s'. Available presets: %s"
                                    % (preset, cb.currentText(), "; ".join(items)))
            return cb.currentText()
        cb.setCurrentText(m[0])
        return m[0]

    def t_label_mw_ladder(self, a):
        vals = self._parse_ladder_values(a.get("ladder_values"))
        if vals:
            self.action(lambda: self._apply_ladder_values(vals), "set_marker_preset")
        if a.get("fix_polarity", True):
            self.action(lambda: self._ensure_dark_bands("auto"), "fix_band_polarity", timeout=90)
        insp = self._cached_inspection({"region": a.get("region")})
        x0, x1, lane_no = self._lane_from_args(a, insp)
        reg = insp["region"]
        y0 = float(a["y0"]) if a.get("y0") is not None else reg["y"]
        y1 = float(a["y1"]) if a.get("y1") is not None else reg["y"] + reg["height"]
        side = a.get("side") or "auto"
        if side == "auto":
            side = "left" if (x0 + x1) / 2.0 < reg["x"] + reg["width"] / 2.0 else "right"
        if side not in ("left", "right"):
            raise ToolError("side must be left, right or auto.")
        opts = {"review": bool(a.get("review")), "snr_min": a.get("min_snr", GEL.DEFAULT_SNR_MIN),
                "rel_min": 0.0, "fix_ladder": True,
                "tune_settings": bool(a.get("tune_settings", True))}
        holder = {}
        self._preset_warning = None

        def run():
            win = self.win
            if a.get("preset"):
                holder["preset"] = self._apply_preset(a["preset"])
            adj = win._get_fully_adjusted_image_for_analysis()
            W, H = adj.width(), adj.height()
            rx0, ry0 = max(0, int(round(x0))), max(0, int(round(y0)))
            rx1, ry1 = min(W, int(round(x1))), min(H, int(round(y1)))
            if rx1 - rx0 < 2 or ry1 - ry0 < 8:
                raise ToolError("Ladder lane rectangle is outside the image.")
            rect = (rx0, ry0, rx1 - rx0, ry1 - ry0)
            region = adj.copy(*rect)
            win._cancel_all_interaction_modes()
            win.auto_marker_side = side
            win._auto_lane_apply_padding = bool(a.get("padding", True))
            pilot = self._start_pilot([])
            pilot.handlers.append(self._peak_dialog_handler(pilot, opts))
            holder["pilot"] = pilot
            self.reveal(win.live_view_label, "AI: Auto Lane (MW ladder)")
            win.process_auto_lane_region(region, rect, False)
            return {"lane_rect": list(rect), "side": side}
        res = self.action(run, "label_mw_ladder", timeout=240, auto_ok_info=True)
        pilot = holder.get("pilot")
        if res.get("status") == "done":
            self._stop_pilots()
            time.sleep(0.8)              # Auto Lane applies padding on the next event-loop pass
        out = {"status": res.get("status"), "method": "Auto Lane (app's Automatic Lane Markers)",
               "ladder_lane": lane_no, "side": side, "preset": holder.get("preset")}
        if self._preset_warning:
            out["preset_warning"] = self._preset_warning
        out.update({k: v for k, v in res.items() if k not in ("status",)})
        if pilot is not None:
            out.update(pilot.report)
            if pilot.errors:
                out["pilot_errors"] = pilot.errors
        if res.get("status") == "done":
            out["markers"] = self.gui(lambda: [{"y": _r(p), "label": l}
                                               for p, l in getattr(self.win, side + "_markers")])
            if not out["markers"]:
                out["warning"] = "No MW markers were placed — no bands found in that lane. Check lane/region."
            chk = [c for c in out.get("band_cleanup", []) if c.get("warning")]
            out["summary"] = ("Labelled %d ladder bands on the %s side: %s.%s%s"
                              % (len(out["markers"]), side,
                                 ", ".join(m["label"] for m in out["markers"] if m["label"]),
                                 (" CHECK: " + chk[0]["warning"]) if chk else "",
                                 (" NOTE: " + self._preset_warning) if self._preset_warning else ""))
            out = dict([("summary", out.pop("summary"))] + list(out.items()))
        elif res.get("status") == "dialog_open":
            out["note"] = ("Noise bands were removed. Review the densitometry dialog (screenshot target="
                           "'dialog') and press OK with respond_to_dialog to place the MW labels.")
        return self._with_status(out)

    # ...................................................................... Auto Gel wizard
    def _wizard_crop_plan(self):
        """Turn the preparation edits made on the main image (crops / straightening) into the
        Auto Gel wizard's own Step 2 settings, then UNDO them on the main image: the image stays
        whole and the wizard crops it (the AI's default crop route). Returns
        {"region": (x, y, w, h), "angle": deg, "margins": (l, r, t, b)} or None."""
        memo = getattr(self, "_prep_memo", None) or {}
        ops = memo.get("ops") or []
        if not ops or memo.get("plan_used"):
            return None
        W0, H0 = self.gui(lambda: (self.win.original_image.width(), self.win.original_image.height()))
        region = None; angle = 0.0
        cur_w, cur_h = W0, H0
        ox = oy = 0.0            # accumulated crop offset after the rotation
        last = None
        for kind, v in ops:
            if kind == "crop" and region is None and angle == 0.0:
                region = (int(v["x"]), int(v["y"]), int(v["width"]), int(v["height"]))
                cur_w, cur_h = region[2], region[3]
            elif kind == "rotate" and angle == 0.0:
                angle = float(v)
                c, s_ = abs(np.cos(np.radians(angle))), abs(np.sin(np.radians(angle)))
                cur_w, cur_h = int(cur_h * s_ + cur_w * c), int(cur_h * c + cur_w * s_)
            elif kind == "crop":
                ox += v["x"]; oy += v["y"]; last = (int(v["width"]), int(v["height"]))
            else:
                return None        # an unexpected order: keep the edits as they are
        if region is None:
            region = (0, 0, W0, H0)
        if last is None:
            margins = (0, 0, 0, 0)
        else:
            l = int(round(ox)); t = int(round(oy))
            margins = (l, max(0, cur_w - l - last[0]), t, max(0, cur_h - t - last[1]))
        # undo the preparation edits on the main image
        n = len(ops)
        def undo():
            for _ in range(n):
                self.win.undo_action_m()
            return (self.win.image_master.width(), self.win.image_master.height())
        size = self.gui(undo, timeout=60)
        if tuple(size) != (W0, H0):
            return None
        memo["plan_used"] = True
        return {"region": region, "angle": angle, "margins": margins}

    def _geometry_changed_since_open(self):
        """True when the open image no longer has the size it was opened with (cropped, padded,
        rotated -- by the user or an earlier AI call). GUI thread."""
        win = self.win
        orig = getattr(win, "original_image", None)
        cur = getattr(win, "image_master", None)
        if orig is None or cur is None or orig.isNull() or cur.isNull():
            return False
        return (orig.width(), orig.height()) != (cur.width(), cur.height())

    def _auto_prepare(self, a, force=False):
        """Before the wizard, make a whole-gel image analyzable, as a careful user would:
        (1) crop to the gel body when the gel fills only part of the image, (2) straighten it once
        when the tilt is clear, (3) once the lane count is known, crop to the lanes between the two
        ladders, from above the top ladder band to above the dye front. All are ordinary, undoable
        edits; each runs at most once per opened image. Skipped when the caller gave a region or
        lanes, or with auto_prepare=false."""
        rep = {}
        serial0 = self.gui(lambda: getattr(self.win, "_image_load_serial", 0))
        memo0 = getattr(self, "_prep_memo", None) or {}
        geom_changed = self.gui(lambda: self._geometry_changed_since_open())
        if force:                         # crop(auto=true): the caller asked for the crop explicitly
            if memo0.get("serial") == serial0 and any(memo0.get(k) for k in
                                                       ("lanes_cropped", "body_cropped", "edges_trimmed", "comb")):
                # A second crop(auto=true) (small models repeat calls) must not crop the
                # already-cropped lanes again.
                rep["note"] = "Already prepared: the image was cropped (or its comb lanes found) before. Nothing cropped again."
                return rep
            if geom_changed:
                rep["note"] = ("The image was already cropped / changed since it was opened, so it was not "
                               "cropped again. Use crop(x, y, width, height) for a specific crop.")
                return rep
            self._prep_memo = None
        reg_ = a.get("region")
        if isinstance(reg_, dict) and reg_:
            # Models often pass the WHOLE image as region (x=0, y=0, full width/height), which used to
            # switch the automatic crop off. A region covering (almost) the whole image is no choice.
            try:
                W_, H_ = self.gui(lambda: (self.win.image.width(), self.win.image.height()))
                if float(reg_.get("width", 0)) * float(reg_.get("height", 0)) >= 0.9 * W_ * H_:
                    a.pop("region", None)
                    rep["ignored_region"] = "the region given covered the whole image; the lanes region is found automatically"
            except Exception:
                pass
        if a.get("region") or a.get("lanes") or a.get("auto_prepare") is False:
            return rep
        serial = self.gui(lambda: getattr(self.win, "_image_load_serial", 0))
        memo = getattr(self, "_prep_memo", None)
        if not memo or memo.get("serial") != serial:
            memo = self._prep_memo = {"serial": serial}

        def region_now():
            return self.gui(lambda: self._analysis_region(None), timeout=60)

        def crop_to(box, origin, why, key):
            box = {"x": box["x"] + origin[0], "y": box["y"] + origin[1], "width": box["width"], "height": box["height"]}
            self.t_crop(dict(box))
            memo.setdefault("ops", []).append(("crop", dict(box)))
            memo[key] = True
            rep.setdefault("cropped", []).append({"to": box, "why": why})

        labelled = self.gui(lambda: bool(self.win.left_markers or self.win.right_markers or self.win.top_markers))
        try:
            if "raw" not in memo and geom_changed and not force:
                # cropped / rotated already (by the user or an earlier call): never crop again
                memo["raw"], memo["whole_why"] = False, None
                rep["already_cropped"] = True
            if "raw" not in memo and not labelled:
                # Whole gel with its comb visible: the wells give the lanes directly, so the image
                # is NOT cropped -- the Auto Gel wizard places every lane under its well, from the
                # top ladder band to the dye front (gba_ai_gel.detect_comb_lanes).
                try:
                    gray_c, mv_c = region_now()[:2]
                    sig_c = GEL.band_signal(gray_c, mv_c, dark_bands=True)
                    comb = GEL.detect_comb_lanes(sig_c)
                    if not comb:
                        # no visible comb: the gel body still gives a lane count, kept as the
                        # estimate for Full control (the image is prepared as before)
                        gl = GEL.detect_gel_lanes(sig_c)
                        if gl and gl.get("quads"):
                            memo["lane_est"] = len(gl["quads"])
                except Exception:
                    comb = None
                if comb and len(comb.get("quads") or []) >= 3:
                    memo["raw"], memo["whole_why"], memo["comb"] = False, None, comb
                    rep["comb_lanes"] = {"lanes": len(comb["quads"]),
                                         "ladder_lanes": [i + 1 for i in comb.get("ladder_lanes") or []],
                                         "note": "whole gel: lanes taken from the comb wells; the image is not cropped"}
            if "raw" not in memo:
                # Prepared: any UNLABELLED image of a whole gel -- a raw 16-bit imager file, or an 8-bit
                # / RGB export or photo that still shows the surround, the comb wells or the dye front.
                # Decided from the content, not the bit depth (8-bit exports used to be analysed whole,
                # wells and edges included). A figure already cropped to its lanes is left as it is.
                gray0, mv0 = region_now()[:2]
                # grey level of the surround (image border), used later to trim slanted gel edges
                _b = max(2, int(0.02 * min(gray0.shape)))
                memo["surround"] = float(np.median(np.concatenate([gray0[:_b].ravel(), gray0[-_b:].ravel(),
                                                                  gray0[:, :_b].ravel(), gray0[:, -_b:].ravel()])))
                if force:
                    memo["raw"], memo["whole_why"] = True, "crop requested"
                elif labelled:
                    memo["raw"], memo["whole_why"] = False, None
                elif mv0 >= 65535:
                    memo["raw"], memo["whole_why"] = True, "16-bit imager file"
                else:
                    why = None
                    body0 = GEL.find_gel_body(gray0)
                    if (body0 and body0.get("fill", 0) >= 0.6
                            and body0["width"] * body0["height"] < 0.85 * gray0.shape[0] * gray0.shape[1]):
                        why = "the gel fills only part of the image"
                    else:
                        sug0 = GEL.suggest_gel_region(gray0, mv0, dark_bands=True, n_lanes=None)
                        if sug0 and sug0["width"] * sug0["height"] < 0.8 * gray0.shape[0] * gray0.shape[1]:
                            why = "the image includes the comb wells, gel edges or dye front"
                    memo["raw"], memo["whole_why"] = bool(why), why
                if memo["raw"]:
                    rep["whole_gel"] = memo["whole_why"]
            if not memo["raw"]:
                return rep
            if not memo.get("body"):
                gray, mv, origin, cbx, size = region_now()
                body = GEL.find_gel_body(gray)
                memo["body"] = True
                if (body and body.get("fill", 0) >= 0.6
                        and body["width"] * body["height"] < 0.85 * gray.shape[0] * gray.shape[1]):
                    crop_to(body, origin, "kept the gel, removed the empty surround", "body_cropped")
            if not memo.get("straightened") and not labelled:
                est = GEL.estimate_rotation(self.gui(self._tilt_image, timeout=60))
                memo["straightened"] = True
                if abs(est["angle_deg"]) >= 0.5 and est.get("confidence", 1.0) >= 1.3:
                    self._rotate_image("rotate", {"angle_deg": est["angle_deg"]})
                    rep["straightened_deg"] = est["angle_deg"]
                    memo.setdefault("ops", []).append(("rotate", round(est["angle_deg"] * 20.0) / 20.0))
                    gray, mv, origin, cbx, size = region_now()        # remove the new corners
                    body = GEL.find_gel_body(gray)
                    if body and body["width"] * body["height"] < 0.95 * gray.shape[0] * gray.shape[1]:
                        crop_to(body, origin, "removed the corners left by straightening", "body_cropped2")
            expected = a.get("expected_lanes") or (getattr(self, "_expected_lanes_memo", None) or (None, None))[1]
            if not memo.get("lanes_cropped") and (expected or force):     # whole-gel image, lane count known
                gray, mv, origin, cbx, size = region_now()
                n_ = int(expected) if expected else None
                ana = GEL.analyze(gray, mv, gel_type="auto", expected_lanes=n_)
                sug = GEL.suggest_gel_region(gray, mv, analysis=ana, dark_bands=True, n_lanes=n_)
                A_ = gray.shape[0] * gray.shape[1]
                keep = None
                if sug and sug["width"] * sug["height"] < 0.8 * A_:
                    memo["ladders_at_ends"] = True        # the crop was built from the two end ladders
                    if n_ and not sug.get("ladder_scan"):
                        # lane grid implied by the two ladders: lane k is centred at left ladder + (k-1) * pitch
                        # (not when one ladder was only found by pattern: its x can be a fraction of a lane off,
                        # so the lanes are then found inside the crop instead)
                        memo["lane_grid"] = {"n": n_, "pitch": float(sug["pitch"]),
                                             "first": float(sug["ladder_x"][0] - sug["x"])}
                    crop_to(sug, origin, "lanes between the two ladders, from above the top ladder band to %s"
                            % ("just above the dye front" if sug.get("dye_front_y") else "below the bottom ladder band"),
                            "lanes_cropped")
                    sp_ = float(np.median(np.diff(sug["ladder_bands"]))) if len(sug.get("ladder_bands") or []) > 1 else 20.0
                    keep = (sug["ladder_x"][0] - sug["x"] - 0.35 * sug["pitch"], sug["ladder_bands"][0] - sug["y"] - 0.8 * sp_,
                            sug["ladder_x"][1] - sug["x"] + 0.35 * sug["pitch"], sug["height"] - 2)
                    region_ = sug
                else:
                    # BACKUP: no ladder pair at the two ends -> still remove the comb wells above and the dye
                    # front below (full width), from the ladder lane the analysis finds
                    fb = GEL.fallback_lane_region(gray, mv, n_lanes=n_, analysis=ana)
                    region_ = None
                    if fb and fb["width"] * fb["height"] < 0.92 * A_:
                        crop_to(fb, origin, fb["method"], "lanes_cropped")
                        keep = (0, fb["ladder_bands"][0] - fb["y"] - 20, fb["width"], fb["height"] - 2)
                        region_ = fb
                    elif not sug:
                        rep["check"] = ("No lanes region was found (no ladder at both ends and no clear ladder lane): the "
                                        "whole gel is analyzed. Take a screenshot; if wells or the dye front are inside, "
                                        "crop(x, y, width, height) to the lanes and call auto_analyze_gel again.")
                if region_ is not None:
                    dye = region_.get("dye_front_y")
                    if dye is not None:
                        # the dye front is a guide, not a band: it marks where migration ends and lies
                        # below the crop, so it can never be labelled as the smallest ladder band
                        rep["dye_front"] = {"y_before_crop": int(dye + origin[1]),
                                            "use": "bottom limit of the crop (halfway between it and the lowest band); "
                                                   "not a band -- excluded from ladder labels and densitometry"}
                    # slanted gel edges: trim wedges of surround left at the borders of the crop
                    g2, mv2, origin2 = region_now()[:3]
                    clear2 = getattr(self, "_analysis_clear", None)
                    tr = GEL.trim_slanted_edges(g2, keep=keep, surround=memo.get("surround"),
                                                outside=clear2 if (clear2 is not None and clear2.shape == g2.shape) else None)
                    if tr and tr["width"] * tr["height"] < 0.995 * g2.shape[0] * g2.shape[1]:
                        crop_to(tr, origin2, "trimmed the slanted gel edges (%s px)"
                                % ", ".join("%s %d" % (k, v) for k, v in tr["trimmed"].items() if v), "edges_trimmed")
                        if memo.get("lane_grid"):
                            memo["lane_grid"]["first"] -= tr["x"]
        except ToolError as e:
            rep["note"] = str(e)
        return rep

    def t_auto_analyze_gel(self, a):
        if a.get("path"):                       # small models skip open_image: open it here
            cur = self.gui(lambda: str(getattr(self.win, "image_path", "") or ""))
            if os.path.abspath(str(a["path"])) != os.path.abspath(cur or "-"):
                r = self.t_open_image({"path": a["path"]})
                if isinstance(r, dict) and r.get("status") == "dialog_open":
                    return r
        multi_note = None
        if not a.get("region") and not a.get("lanes"):
            # v9.9.7: several separate images on the canvas (Image 1, Image 2, Image 3 ...): one
            # gel is analyzed at a time -- the one asked for (image=N), else the Adjustment
            # Target, else Image 1 -- in its own area, the images staying separate layers
            def pick():
                w = self.win
                placed = [i for i in w._layer_ids() if w._overlay_layer_placed(i)]
                if len(placed) < 2 or not w._overlay_layers_live():
                    return None
                want = a.get("image")
                idx = int(want) if want is not None else (w._transform_layer_idx() or placed[0])
                if idx not in placed:
                    raise ToolError("image must be one of %s (the images on the canvas)." % placed)
                b = w._layer_visible_box(idx)
                W_, H_ = w.image.width(), w.image.height()
                x0, y0 = max(0, int(b[0])), max(0, int(b[1]))
                x1, y1 = min(W_, int(round(b[2]))), min(H_, int(round(b[3])))
                area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
                if x1 - x0 < 8 or y1 - y0 < 8 or (x1 - x0) * (y1 - y0) < 0.5 * area:
                    raise ToolError("Image %d is (mostly) outside the canvas now: the last analysis cut the "
                                    "canvas to the gel it analyzed. history(action='undo') brings the whole "
                                    "picture back; then auto_analyze_gel(image=%d)." % (idx, idx))
                return idx, placed, {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}
            got = self.gui(pick)
            if got:
                idx, placed, reg = got
                a = dict(a); a["region"] = reg; a.setdefault("fix_polarity", False)
                others = [i for i in placed if i != idx]
                multi_note = ("The canvas holds %d separate images; Image %d was analyzed (its own area, the images "
                              "stay separate). For the others call auto_analyze_gel(image=%s)."
                              % (len(placed), idx, " / ".join(str(i) for i in others)))
        vals = self._parse_ladder_values(a.get("ladder_values"))
        if vals:
            self.action(lambda: self._apply_ladder_values(vals), "set_marker_preset")
        if a.get("fix_polarity", True):
            pol = self.action(lambda: self._ensure_dark_bands("auto"), "fix_band_polarity", timeout=90)
        else:
            pol = None
        prep = self._auto_prepare(a)
        self._preset_warning = None
        if a.get("preset") and not vals:
            self.action(lambda: self._apply_preset(a["preset"]), "set_marker_preset")
        insp = self._inspect({"region": a.get("region"), "expected_lanes": a.get("expected_lanes")},
                             remember_lanes=True)
        raw_file = bool((getattr(self, "_prep_memo", None) or {}).get("raw"))
        comb = (getattr(self, "_prep_memo", None) or {}).get("comb")
        lanes_doubtful = bool(insp.get("lane_warning") or insp.get("lane_count_estimated") or not insp.get("ladder_lanes"))
        if comb and not a.get("expected_lanes") and not a.get("lanes"):
            lanes_doubtful = False            # the comb wells give the lane count
        # raw imager files (comb, edges, dye front) give garbage when the lanes are guessed, so the
        # tool asks; an already prepared figure keeps the wizard's own lane finding (note added below)
        if (not a.get("expected_lanes") and not a.get("lanes") and not insp.get("expected_lanes_used")
                and ((raw_file and lanes_doubtful) or (insp["n_lanes"] < 3 and not comb))):
            n_est = insp.get("lane_count_estimated") or insp["n_lanes"]
            n_est = (getattr(self, "_prep_memo", None) or {}).get("lane_est") or n_est
            if self.autonomous() and not a.get("_assumed_lanes") and int(n_est or 0) >= 3:
                # Full control: do not stop -- use the best estimate and say so
                res_ = self.t_auto_analyze_gel(dict(a, expected_lanes=int(n_est), _assumed_lanes=int(n_est)))
                if isinstance(res_, dict):
                    res_["assumed"] = {"lanes": int(n_est),
                                       "why": "the lane spacing was uneven; the best estimate was used "
                                              "(re-run with expected_lanes=N if the user says otherwise)"}
                return res_
            return self._with_status({
                "status": "needs_user_input",
                "summary": ("STOP AND ASK THE USER (do not answer it yourself): how many lanes does this gel "
                            "have, counting the ladder lanes? (I found about %d, but the spacing is uneven.) "
                            "When the user answers, call auto_analyze_gel(expected_lanes=<that number>) with "
                            "the same other arguments." % n_est),
                "question_for_user": "How many lanes does this gel have, counting the ladder lanes?",
                "next_call": {"tool": "auto_analyze_gel", "arguments": {"expected_lanes": "<number from the user>"}},
                "prepared": prep, "polarity": (pol or {}).get("result")})
        reg = insp["region"]
        n_insp = insp["n_lanes"]
        # Ladder lanes (1-based, in inspect_gel numbering)
        if a.get("ladder_lanes") is not None:
            ladders = [int(x) for x in a["ladder_lanes"]]
        elif (getattr(self, "_prep_memo", None) or {}).get("ladders_at_ends") and insp["n_lanes"] >= 3:
            ladders = [1, int(insp["n_lanes"])]       # region was cut from ladder to ladder
        else:
            ladders = list(insp["ladder_lanes"])
        dens = bool(a.get("densitometry", True))
        labels = a.get("lane_labels")
        # label_lanes=False means "keep the lane names the user already has". A detected
        # ladder still needs the wizard's Labels & MWM page (to mark the ladder lane and
        # place MW labels), so that page may run — but it must not rename the lanes.
        # Without label_lanes, Top Labels the user loaded or typed are kept (only the app's own
        # default / earlier numbering is replaced by MWM / L1, L2, ...).
        try:
            _user_lbl = bool(self.win.top_labels_user_set())
        except Exception:
            _user_lbl = False
        _ll = a.get("label_lanes")
        rename_lanes = bool(labels) or (bool(_ll) if _ll is not None else not _user_lbl)
        markers = bool(a.get("label_lanes", True)) or bool(ladders)
        explicit = a.get("lanes")
        grid = (getattr(self, "_prep_memo", None) or {}).get("lane_grid")
        if (not explicit and grid and not a.get("region")
                and int(a.get("expected_lanes") or insp.get("expected_lanes_used") or 0) == grid["n"]):
            ox = insp["region"]["x"]                  # analysis-region origin (padding) in image pixels
            p_ = grid["pitch"]
            explicit = [[ox + grid["first"] + (k - 0.5) * p_, ox + grid["first"] + (k + 0.5) * p_]
                        for k in range(grid["n"])]
            explicit[0][0] = max(ox, explicit[0][0]); explicit[-1][1] = min(ox + insp["region"]["width"], explicit[-1][1])
        if explicit:
            try:
                lanes_img = [[float(l[0]), float(l[1])] for l in explicit]
            except Exception:
                raise ToolError("lanes must be a list of [x0, x1] pairs in image pixels.")
        else:
            lanes_img = None
        expected = a.get("expected_lanes")
        if not expected:
            # lane count the user gave earlier for this image (see _inspect remember_lanes)
            expected = insp.get("expected_lanes_used")
        insp_bounds = [[ln["x0"], ln["x1"]] for ln in insp["lanes"]]
        insp_centres = [ln["center_x"] for ln in insp["lanes"]]
        opts = {"review": bool(a.get("review")),
                "snr_min": a.get("min_snr", GEL.DEFAULT_SNR_MIN),
                "rel_min": a.get("min_relative_intensity", GEL.DEFAULT_REL_MIN),
                "clean": bool(a.get("remove_noise_bands", True)), "fix_ladder": True,
                "tune_settings": bool(a.get("tune_settings", True))}
        holder = {}
        plan = None
        if a.get("crop_in_wizard", True):
            try:
                plan = self._wizard_crop_plan()
            except Exception:
                plan = None

        def drive_wizard(pilot):
            AGD = _app_global(self.win, "AutoGelAnalysisDialog")

            def match(w):
                return AGD is not None and isinstance(w, AGD)

            def handle(wz):
                rep = pilot.report.setdefault("wizard", {})

                def fail(msg):
                    rep["error"] = msg
                    pilot.errors.append(msg)
                    wz.reject()

                def step_lanes():
                    try:
                        wz._band_invert = False           # image polarity was fixed above
                        if a.get("lanes_from_display") is not None:
                            wz._lanes_from_display = bool(a.get("lanes_from_display"))
                            self.win.lanes_from_display = wz._lanes_from_display
                            rep["lanes_from_display"] = wz._lanes_from_display
                        wz._band_height = 0.0
                        if plan:
                            # the AI's crop happens HERE, in the wizard's Step 2
                            wz._forced_angle = plan["angle"]
                            wz._prep_sl_rot.setValue(int(round(plan["angle"] * 10.0)))
                            l_, r_, t_, b_ = plan["margins"]
                            for sb, v in ((wz._prep_crop_l, l_), (wz._prep_crop_r, r_),
                                          (wz._prep_crop_t, t_), (wz._prep_crop_b, b_)):
                                sb.setMaximum(max(sb.maximum(), int(v))); sb.setValue(int(v))
                            rep["crop"] = {"in": "Auto Gel Analysis wizard (Step 2)", "region": list(plan["region"]),
                                           "rotation_deg": plan["angle"], "margins_lrtb": list(plan["margins"])}
                        if (getattr(self, "_prep_memo", None) or {}).get("comb") and not lanes_img:
                            # whole gel with its wells found: use the wizard's whole-gel lanes
                            wz._lanes_prefer = "wells"
                            wz._p1_comb_cb.blockSignals(True); wz._p1_comb_cb.setChecked(True)
                            wz._p1_comb_cb.blockSignals(False)
                        wz._lock_geometry_and_go_to_lanes()
                        gx = reg["x"]

                        def set_bounds(bounds):
                            wz._lane_bounds = [[int(max(0, b0 - gx)), int(max(1, b1 - gx))] for b0, b1 in bounds]
                            wz._lane_peaks = np.array([(b[0] + b[1]) // 2 for b in wz._lane_bounds], dtype=int)
                            wz._lane_skew = [[0.0, 0.0] for _ in wz._lane_bounds]
                            wz._lane_quads = [None for _ in wz._lane_bounds]
                            try:
                                wz._p1_count_lbl.setText("Lanes: %d" % len(wz._lane_bounds))
                                wz._redraw_lanes_keep()
                            except Exception:
                                pass
                        comb_wz = getattr(wz, "_comb_result", None)
                        if lanes_img:
                            set_bounds(lanes_img)
                            rep["lanes_source"] = "given by caller"
                        elif comb_wz and (not expected or len(wz._lane_bounds) == int(expected)):
                            # whole gel: the wizard put a lane under every comb well
                            rep["lanes_source"] = "comb wells (whole gel)"
                        elif expected and len(insp_bounds) == int(expected):
                            # inspect_gel already fitted exactly that many lanes (peaks if they
                            # are regular, else a grid snapped to the gaps between lanes)
                            set_bounds(insp_bounds)
                            rep["lanes_source"] = "inspect_gel: %s" % insp["lane_detection"]
                        else:
                            wiz = [[b0 + gx, b1 + gx] for b0, b1 in wz._lane_bounds]
                            if (GEL.lane_layout_warning(wiz) and insp_bounds
                                    and not GEL.lane_layout_warning(insp_bounds)):
                                set_bounds(insp_bounds)
                                rep["lanes_source"] = ("inspect_gel (wizard lanes were uneven): %s"
                                                       % insp["lane_detection"])
                            else:
                                rep["lanes_source"] = "Auto Gel lane detection"
                        n = len(wz._lane_bounds)
                        rep["lanes"] = [[int(b0 + gx), int(b1 + gx)] for b0, b1 in wz._lane_bounds]
                        if n == 0:
                            fail("No lanes were found. Pass expected_lanes or lanes=[[x0,x1],...].")
                            return
                        QTimer.singleShot(250, lambda: step_labels(n))
                    except Exception as e:  # noqa: BLE001
                        fail("lane step failed: %s" % e)

                def step_labels(n):
                    try:
                        lfd = a.get("ladder_from_display")
                        if lfd is not None:
                            self.win.ladder_bands_from_display = bool(lfd)
                            wz._ladder_from_display = bool(lfd)
                            rep["ladder_from_display"] = bool(lfd)
                        rb = a.get("rolling_ball_radius")
                        if rb is not None and hasattr(wz, "_p2_auto_rb_chk"):
                            if str(rb).strip().lower() == "auto":
                                wz._p2_auto_rb_chk.setChecked(True)
                                rep["rolling_ball"] = "auto"
                            else:
                                wz._p2_auto_rb_chk.setChecked(False)
                                wz._p2_sl_rb.setValue(int(round(float(rb))))
                                rep["rolling_ball"] = int(round(float(rb)))
                        centres = [(b0 + b1) / 2.0 + reg["x"] for b0, b1 in wz._lane_bounds]
                        # map inspect_gel ladder lanes onto the wizard's lanes by position
                        lad_idx = set()
                        comb_wz = getattr(wz, "_comb_result", None)
                        if comb_wz and not lanes_img and a.get("ladder_lanes") is None \
                                and len(comb_wz.get("quads") or []) == n and comb_wz.get("ladder_lanes"):
                            lad_idx = set(int(i) for i in comb_wz["ladder_lanes"] if 0 <= int(i) < n)
                        for L in ([] if lad_idx else ladders):
                            if lanes_img or len(insp_centres) != n:
                                if 1 <= L <= len(insp_centres):
                                    cx = insp_centres[L - 1]
                                    lad_idx.add(int(np.argmin([abs(c - cx) for c in centres])))
                            elif 1 <= L <= n:
                                lad_idx.add(L - 1)
                        rep["ladder_lanes"] = sorted(i + 1 for i in lad_idx)
                        if not markers:
                            QTimer.singleShot(0, wz._p2_go_next)     # runs the analysis (blocks)
                            return
                        wz._p2_go_next()                              # → Labels & MWM page
                        # The page is seeded from the app's current top labels; ticking an
                        # MWM box rewrites its edit ("MWM" / "L#"), so remember the seeds.
                        seeded = [e.text() for e in wz._lane_label_edits]
                        k = 0
                        for i, chk in enumerate(wz._mwm_checkboxes):
                            chk.setChecked(i in lad_idx)
                        if not rename_lanes:
                            for edt, txt in zip(wz._lane_label_edits, seeded):
                                edt.setText(txt)
                            rep["lane_labels"] = [e.text() for e in wz._lane_label_edits]
                            rep["lane_labels_kept"] = True
                            QTimer.singleShot(self.step_delay() + 250, wz._p3_go_next)
                            return
                        for i, edt in enumerate(wz._lane_label_edits):
                            if labels and i < len(labels) and str(labels[i]).strip():
                                edt.setText(str(labels[i]))
                            elif i in lad_idx:
                                edt.setText("MWM")
                            else:
                                k += 1
                                edt.setText("L%d" % k)
                        rep["lane_labels"] = [e.text() for e in wz._lane_label_edits]
                        QTimer.singleShot(self.step_delay() + 250, wz._p3_go_next)   # blocks in dialog
                    except Exception as e:  # noqa: BLE001
                        fail("label step failed: %s" % e)

                try:
                    wz._p0_markers_chk.setChecked(markers)
                    wz._p0_density_chk.setChecked(dens)
                    wz._p0_crop_chk.setChecked(bool(a.get("padding", True)))
                    wz._go_to_phase1()
                    QTimer.singleShot(400, step_lanes)
                except Exception as e:  # noqa: BLE001
                    fail("start failed: %s" % e)
                return None
            return match, handle

        def run():
            win = self.win
            adj = win._get_fully_adjusted_image_for_analysis()
            W, H = adj.width(), adj.height()
            if plan:
                rect = tuple(int(v) for v in plan["region"])
                rect = (max(0, rect[0]), max(0, rect[1]), min(W - max(0, rect[0]), rect[2]), min(H - max(0, rect[1]), rect[3]))
            else:
                x0, y0 = max(0, reg["x"]), max(0, reg["y"])
                x1, y1 = min(W, reg["x"] + reg["width"]), min(H, reg["y"] + reg["height"])
                rect = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
            region_q = adj.copy(*rect)
            pil = win.convert_qimage_to_grayscale_pil(region_q)
            color_np = win.qimage_to_numpy(region_q)
            win._cancel_all_interaction_modes()
            pilot = self._start_pilot([])
            pilot.handlers.append(drive_wizard(pilot))
            if dens or ladders:
                pilot.handlers.append(self._peak_dialog_handler(pilot, opts))
            holder["pilot"] = pilot
            self.reveal(win.live_view_label, "AI: Auto Analyze Gel")
            try:
                display_np = win.qimage_to_numpy(win.image.copy(*rect))   # main-preview look (display only)
            except Exception:
                display_np = None
            win._aag_open_wizard(pil, rect, is_quad=False, color_np=color_np, display_np=display_np)
            return {"gel_region": list(rect)}
        res = self.action(run, "auto_analyze_gel", timeout=300, auto_ok_info=True)
        pilot = holder.get("pilot")
        if res.get("status") == "done":
            self._stop_pilots()
            time.sleep(1.0)              # padding + results window are applied on the next pass
        out = {"status": res.get("status"),
               "method": "Auto Analyze Gel wizard (app) + noise-gated band cleanup",
               "polarity": (pol or {}).get("result")}
        if prep:
            out["prepared"] = prep
        out.update({k: v for k, v in res.items() if k != "status"})
        if pilot is not None:
            out.update(pilot.report)
            if pilot.errors:
                out["pilot_errors"] = pilot.errors
        if res.get("status") == "done":
            self._last_ladder_lanes = set((out.get("wizard") or {}).get("ladder_lanes") or [])
            out["results"] = self._results_summary()
            if not ladders:
                out["note"] = ("No ladder lane was marked, so no MW labels were placed. If there is a "
                               "ladder, ask the user which lane and run label_mw_ladder or re-run with "
                               "ladder_lanes=[n].")
            cands = [c for c in insp["standard_series_candidates"] if c["confidence"] >= 0.5]
            if cands and not out["results"].get("standards"):
                c = cands[0]
                out["question_for_user"] = (
                    "Lanes %s have a similar-size band at y≈%d with intensities %s× the weakest "
                    "(looks like a standard series). If the user ALREADY told you the amounts, call "
                    "quantify_with_standards now with standards=[{lane, quantity}, ...]; otherwise "
                    "ask the user for the amount in each lane."
                    % (", ".join(map(str, c["lanes"])), c["y"], ":".join(map(str, c["ratio_to_weakest"]))))
        elif res.get("status") == "dialog_open":
            out["note"] = ("Noise bands were removed. Review the densitometry dialog, then press OK "
                           "with respond_to_dialog; afterwards call get_analysis_results.")
        if self._preset_warning:
            out["preset_warning"] = self._preset_warning
        if res.get("status") == "done":
            lanes = out["results"]["lanes"]
            wz = out.get("wizard") or {}
            pre = []
            if prep.get("straightened_deg") is not None:
                pre.append("straightened by %+.2f°" % prep["straightened_deg"])
            for c in prep.get("cropped", []):
                pre.append("cropped (%s)" % c["why"])
            bits = (["Prepared the image: %s." % ", ".join(pre)] if pre else []) + [
                    "Densitometry done on %d lanes (%s)." % (len(lanes), wz.get("lanes_source", "?")),
                    "Ladder lanes: %s." % (", ".join(map(str, wz.get("ladder_lanes") or [])) or "none"),
                    "Number of bands found per lane: %s." % ", ".join("lane %s: %d" % (k, v["bands"]) for k, v in lanes.items())]
            chk = [c for c in out.get("band_cleanup", []) if c.get("warning")]
            if chk:
                bits.append("CHECK: " + chk[0]["warning"])
            if lanes_doubtful and not a.get("expected_lanes") and not insp.get("expected_lanes_used") and not explicit:
                bits.append("CHECK: the lane spacing looked uneven; ASK THE USER how many lanes the gel has and, if "
                            "it differs from %d, re-run auto_analyze_gel(expected_lanes=<number>)." % len(lanes))
            if out.get("question_for_user"):
                bits.append("ASK THE USER: " + out["question_for_user"])
            if self._preset_warning:
                bits.append("NOTE: " + self._preset_warning)
            if multi_note:
                bits.insert(0, multi_note)
            out = dict([("summary", " ".join(bits))] + list(out.items()))
        if multi_note and isinstance(out, dict):
            out["multi_image"] = multi_note
        return self._with_status(out)

    def _results_summary(self):
        def run():
            win = self.win
            areas = getattr(win, "latest_multi_lane_peak_areas", {}) or {}
            qty = getattr(win, "latest_multi_lane_calculated_quantities", {}) or {}
            lanes = {}
            for lid, ar in areas.items():
                tot = float(sum(ar)) or 0.0
                lanes[str(lid)] = {"bands": len(ar), "areas": [round(float(x), 3) for x in ar],
                                   "percent_of_lane": [round(100.0 * x / tot, 2) if tot else 0.0 for x in ar],
                                   "quantities": [round(float(q), 4) for q in (qty.get(lid) or [])]}
            std = getattr(win, "quantities_peak_area_dict", {}) or {}
            return {"lanes": lanes,
                    "standards": {str(k): round(float(v), 3) for k, v in std.items()},
                    "left_markers": len(getattr(win, "left_markers", []) or []),
                    "right_markers": len(getattr(win, "right_markers", []) or []),
                    "top_labels": [str(l) for _, l in (getattr(win, "top_markers", []) or [])]}
        return self.gui(run)

    # ...................................................................... standards
    def t_quantify_with_standards(self, a):
        stds = a.get("standards") or []
        if len(stds) < 2:
            raise ToolError("Give at least 2 standards: [{lane: <lane id>, quantity: <amount>}, ...].")
        model = a.get("model") or "Linear"
        band = a.get("band") or "strongest"

        def run():
            win = self.win
            areas_by = getattr(win, "latest_multi_lane_peak_areas", {}) or {}
            if not areas_by:
                raise ToolError("No densitometry results yet. Run auto_analyze_gel (densitometry=true) "
                                "or define_lane_regions + analyze_lanes first.")
            keyed = {str(k): (k, v) for k, v in areas_by.items()}
            pairs, used = {}, []
            for s in stds:
                try:
                    lid, q = str(int(s["lane"])), float(s["quantity"])
                except (KeyError, TypeError, ValueError):
                    raise ToolError("Each standard needs lane (number) and quantity (number).")
                if int(lid) in (getattr(self, "_last_ladder_lanes", None) or set()):
                    raise ToolError("Lane %s is a molecular-weight ladder, not a standard. Ask the user which "
                                    "lanes hold standards and the amount loaded in each; never guess amounts." % lid)
                if lid not in keyed or not keyed[lid][1]:
                    with_bands = sorted((k for k, (_, v) in keyed.items() if v), key=lambda x: (len(x), x))
                    raise ToolError("Lane %s has no measured bands%s. Lanes with at least one band: %s. "
                                    "Pick standards among those lanes, or re-run the analysis with lower "
                                    "min_snr / min_relative_intensity if the band was removed as noise."
                                    % (lid, " (it is empty after noise cleanup)" if lid in keyed else
                                       " (no such lane)", ", ".join(with_bands) or "none"))
                ar = [float(x) for x in keyed[lid][1]]
                if band == "total":
                    area, which = sum(ar), "all bands"
                elif isinstance(band, int) or (isinstance(band, str) and band.isdigit()):
                    bi = int(band) - 1
                    if not 0 <= bi < len(ar):
                        raise ToolError("Lane %s has only %d bands." % (lid, len(ar)))
                    area, which = ar[bi], "band %d" % (bi + 1)
                else:
                    bi = int(np.argmax(ar))
                    area, which = ar[bi], "band %d (strongest)" % (bi + 1)
                pairs.setdefault(q, []).append(area)
                used.append({"lane": int(lid), "quantity": q, "area": round(area, 3), "band": which})
            std = {q: float(np.mean(v)) for q, v in pairs.items()}
            if len(std) < 2:
                raise ToolError("Need at least 2 DIFFERENT quantities.")
            # a model needs more standards than parameters; otherwise it cannot be fitted (4PL
            # used to return 0 for every band) or passes exactly through every point (R² = 1).
            need = {"Linear": 2, "Power (Log-Log)": 2, "Polynomial (Deg 2)": 3,
                    "Polynomial (Deg 3)": 4, "4-PL Sigmoidal": 5}.get(model, 2)
            if len(std) < need:
                raise ToolError("The %s model needs at least %d different standard amounts; %d were given. "
                                "Use 'Power (Log-Log)' or 'Linear', or add standards." % (model, need, len(std)))
            exact = {"Polynomial (Deg 2)": 3, "Polynomial (Deg 3)": 4, "4-PL Sigmoidal": 4}.get(model) == len(std)
            if not a.get("replace", True):
                merged = dict(getattr(win, "quantities_peak_area_dict", {}) or {})
                merged.update(std)
                std = merged
            win.save_state()
            win.quantities_peak_area_dict = std
            win.latest_standard_curve_model = model
            win.standard_protein_values.setText(", ".join("%.2f" % q for q in std))
            win.standard_protein_areas_text.setText(", ".join("%.3f" % v for v in std.values()))
            win._requantify_loaded_results(only_existing=False)
            for fn in ("_refresh_sample_results_text", "_sync_table_window_standards"):
                try:
                    getattr(win, fn)()
                except Exception:
                    pass
            win.is_modified = True
            fit_fn = _app_global(win, "fit_quant_standard_curve")
            fit = fit_fn(model, list(std.keys()), list(std.values())) if fit_fn else None
            q_by = getattr(win, "latest_multi_lane_calculated_quantities", {}) or {}
            std_lanes = {u["lane"] for u in used}
            lanes = {}
            qmin, qmax = min(std), max(std)
            for lid, ar in areas_by.items():
                qs = [round(float(x), 4) for x in (q_by.get(lid) or [])]
                role = ("standard" if int(lid) in std_lanes else
                        "ladder" if int(lid) in (getattr(self, "_last_ladder_lanes", None) or set())
                        else "sample")
                lanes[str(lid)] = {"role": role,
                                   "areas": [round(float(x), 3) for x in ar], "quantities": qs,
                                   "outside_standard_range": [i + 1 for i, x in enumerate(qs)
                                                              if x < qmin or x > qmax]}
            out = {"standards_used": used, "model": model, "unit": a.get("unit") or "",
                   "lanes": lanes}
            if exact:
                out["warning_exact_fit"] = ("%s with %d standards passes exactly through every standard, so its "
                                            "R² is 1 by construction and says nothing about the fit. Prefer a "
                                            "model with fewer parameters." % (model, len(std)))
            if fit:
                out["fit"] = {"equation": fit.get("equation"), "r_squared": round(float(fit["r_squared"]), 5)}
                if fit["r_squared"] < 0.95:
                    alt = "Polynomial (Deg 2)" if "Power" in model else "Power (Log-Log)"
                    out["warning"] = ("Standard curve R² = %.3f is poor. Usually the highest standards are "
                                      "saturated (see is_saturated in get_analysis_results): leave them out, "
                                      "or try model='%s'." % (fit["r_squared"], alt))
            unit = (" " + out["unit"]) if out["unit"] else ""
            samp = ["lane %s: %s" % (k, ", ".join("%g%s" % (q, unit) for q in v["quantities"]))
                    for k, v in lanes.items() if v["role"] == "sample" and v["quantities"]]
            out = dict([("summary", "Standard curve %s (R²=%s). Sample amounts — %s.%s"
                         % (model, out.get("fit", {}).get("r_squared", "?"), "; ".join(samp) or "no sample lanes",
                            (" WARNING: " + out["warning"]) if out.get("warning") else ""))]
                       + list(out.items()))
            return out
        return self._with_status(self.action(run, "quantify_with_standards"))

    # ...................................................................... combine gel + blot
    def t_combine_images(self, a):
        path = os.path.abspath(os.path.expanduser(str(a.get("path") or "")))
        if not os.path.isfile(path):
            raise ToolError("File not found: %s" % path)
        placement = a.get("placement") or "below"
        if placement not in ("below", "above", "right", "left"):
            raise ToolError("placement must be below, above, right or left.")
        gap = max(0, int(a.get("gap") or 20))
        ext = os.path.splitext(path)[1].lower()
        self.file_answers = []

        def run():
            win = self.win
            if not win._has_image():
                raise ToolError("Open the first image (the gel) before combining.")
            ov = QImage(path)
            if ov.isNull():
                try:
                    from PIL import Image as _PIL
                    ov = win.numpy_to_qimage(np.array(_PIL.open(path)))
                except Exception as e:  # noqa: BLE001
                    raise ToolError("Could not read %s: %s" % (path, e))
            bw, bh = ov.width(), ov.height()
            img = win.image
            W, H = img.width(), img.height()
            l, r, t, b = (int(v) for v in win._measure_transparent_margins())
            cw, ch = W - l - r, H - t - b
            if a.get("scale_percent"):
                s = float(a["scale_percent"]) / 100.0
            elif a.get("fit", True):
                s = (cw / float(bw)) if placement in ("below", "above") else (ch / float(bh))
            else:
                s = 1.0
            s_req = s
            s = max(0.10, min(3.0, s))
            sw, sh = int(np.ceil(bw * s)), int(np.ceil(bh * s))
            nl, nr, nt, nb = l, r, t, b
            if placement == "below":
                nb = b + gap + sh
            elif placement == "above":
                nt = t + gap + sh
            elif placement == "right":
                nr = r + gap + sw
            else:
                nl = l + gap + sw
            for side, v in (("left", nl), ("right", nr), ("top", nt), ("bottom", nb)):
                getattr(win, side + "_padding_input").setText(str(int(v)))
            win.finalize_image()
            img = win.image
            W2, H2 = img.width(), img.height()
            cx0, cy0 = nl, nt
            cx1, cy1 = W2 - nr, H2 - nb
            if placement == "below":
                px, py = cx0 + (cw - sw) / 2.0, cy1 + b + gap
            elif placement == "above":
                px, py = cx0 + (cw - sw) / 2.0, cy0 - t - gap - sh
            elif placement == "right":
                px, py = cx1 + r + gap, cy0 + (ch - sh) / 2.0
            else:
                px, py = cx0 - l - gap - sw, cy0 + (ch - sh) / 2.0
            px, py = int(round(px)), int(round(py))
            # load the second image as Overlay 2 through the app's own loader
            self.file_answers = [(path, _IMAGE_EXT_FILTERS.get(ext, ""))]
            win.load_overlay_image()
            self.file_answers = []
            if getattr(win, "image2_original", None) is None or win.image2_original.isNull():
                raise ToolError("The app could not load %s as an overlay." % path)
            # polarity of the second image: show dark bands on light, like the gel
            pol_mode = a.get("band_polarity") or "auto"
            pol = None
            if pol_mode != "as_is":
                arr = win.qimage_to_numpy(win.image2_original)
                if arr is not None:
                    # the app's own reading (transparent padding ignored, stained color gels)
                    pol = win._image_band_polarity(win.image2_original).get("polarity")
                    want_inv = (pol == "light_bands") if pol_mode == "auto" else (pol_mode == "invert")
                    win.image2_adjustments["is_inverted"] = bool(want_inv)
                    try:
                        win._update_overlay_preview(2)
                    except Exception:
                        pass
            steps = win.OVERLAY_RESIZE_STEPS_PER_PERCENT
            win.image2_resize_slider.setValue(int(round(s * 100 * steps)))
            win._update_overlay_slider_ranges()
            win.image2_left_slider.setValue(px)
            win.image2_top_slider.setValue(py)
            win.image2_position = (px, py)
            cbx = getattr(win, "adjustment_context_combo", None)
            if cbx is not None:
                cbx.setCurrentText("Main Image")
            win.is_in_dedicated_edit_mode = False
            win.update_live_view()
            out = {"placed": path, "placement": placement, "position": [px, py],
                   "scale_percent": round(s * 100, 2), "size_on_canvas": [sw, sh],
                   "canvas": [W2, H2], "padding": {"left": nl, "right": nr, "top": nt, "bottom": nb},
                   "second_image_polarity": pol,
                   "second_image_inverted": bool(win.image2_adjustments.get("is_inverted"))}
            if abs(s - s_req) > 1e-6:
                out["warning"] = "Scale clamped to %.0f%% (allowed 10-300%%)." % (s * 100)
            if a.get("rasterize"):
                win.finalize_combined_image()
                out["rasterized"] = True
                out["canvas"] = [win.image.width(), win.image.height()]
            return out
        res = self.action(run, "combine_images", timeout=180, auto_ok_info=True)
        self.file_answers = []
        res["note"] = ("The second image is a separate layer (Overlap Images tab ▸ Image 2) until "
                       "rasterized; save_image / export_pptx include it either way. Annotate it with "
                       "add_text / add_shape (its y-range is in 'position' + 'size_on_canvas').")
        return self._with_status(res)

    # ...................................................................... results files
    # Densitometry numbers for the AI come from the SAME files a person exports: the results
    # window's "Export All Lanes to Excel" workbook (or CSV made from it) is written, read back
    # and returned, so what the AI reports always matches what the user can open.
    def _results_window(self):
        """The app's Analysis Results window for the current analysis (opened if needed).
        GUI thread only."""
        win = self.win
        has = bool(getattr(win, "latest_multi_lane_peak_areas", None)) or bool(getattr(win, "latest_peak_areas", None))
        if not has:
            raise ToolError("There are no densitometry results yet. Run auto_analyze_gel (or "
                            "define_lane_regions + analyze_lanes) first.")
        tw = getattr(win, "table_window_instance", None)
        try:
            alive = tw is not None and _is_valid(tw) and tw.isVisible()
        except RuntimeError:
            alive = False
        if not alive:
            win.open_table_window()
            tw = getattr(win, "table_window_instance", None)
        if tw is None or not getattr(tw, "current_results_data", None):
            raise ToolError("The results window has no current analysis to export.")
        self._pin = tw
        return tw

    @staticmethod
    def _closure_obj(func, name):
        """A class defined in the app's closure (e.g. BandComparisonDialog), found through a
        method that uses it."""
        f = getattr(func, "__func__", func)
        for n, cell in zip(f.__code__.co_freevars, f.__closure__ or ()):
            if n == name:
                return cell.cell_contents
        obj = getattr(f, "__globals__", {}).get(name)
        if obj is not None:
            return obj
        raise ToolError("Internal: %s is not reachable." % name)

    def _results_name(self, tw, a):
        name = str(a.get("name") or "").strip()
        w = getattr(tw, "analysis_name_input_widget", None)
        if name and w is not None:
            w.setText(name)
        return name or ((w.text().strip() if w is not None else "") or tw.source_image_name_current)

    @staticmethod
    def _parse_results_workbook(path):
        """Read an Excel workbook exported by the results window into plain data:
        bands (one record per band), lane totals, standard curve points, band comparisons
        (per measure) and the raw cell values of every sheet. Percentages are returned as
        percent (0-100), the way the window shows them."""
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        out = {"file": path, "sheets": {}, "bands": [], "lane_totals": [],
               "standard_curve": [], "band_comparisons": {}}

        def pct(v):
            return None if v is None else round(float(v) * 100.0, 4)

        def num(v):
            try:
                return None if v is None or v == "" else float(v)
            except (TypeError, ValueError):
                return v
        for ws in wb.worksheets:
            rows = []
            for r in ws.iter_rows(values_only=True):
                vals = list(r)
                while vals and vals[-1] in (None, ""):
                    vals.pop()
                rows.append(vals)
            while rows and not rows[-1]:
                rows.pop()
            out["sheets"][ws.title] = rows
            if ws.title == "Summary":
                has_conc = any(vals and vals[0] == "Lane ID" and len(vals) > 6
                               and str(vals[6] or "").startswith("Concentration") for vals in rows)
                for vals in rows:
                    if len(vals) < 3 or vals[0] in (None, "Lane ID"):
                        continue
                    lane = vals[0]
                    if isinstance(lane, float) and lane.is_integer():
                        lane = int(lane)
                    lane = str(lane).replace("Lane ", "", 1)
                    label = str(vals[1] or "")
                    v = (vals + [None] * 6)[:6]
                    if label.startswith("Band "):
                        rec = {"lane": lane, "band": int(label.split()[1]),
                               "intensity": num(v[2]), "band_pct": pct(v[3]),
                               "lane_pct": pct(v[4]), "quantity": num(v[5])}
                        if has_conc:
                            rec["concentration"] = num(vals[6]) if len(vals) > 6 else None
                        out["bands"].append(rec)
                    elif label in ("All bands", "Whole lane"):
                        out["lane_totals"].append({"lane": lane, "row": label, "intensity": num(v[2]),
                                                   "band_pct": pct(v[3]), "lane_pct": pct(v[4]),
                                                   "quantity": num(v[5])})
            elif ws.title == "Standard Curve Data":
                for vals in rows[1:]:
                    if len(vals) >= 2 and vals[0] is not None:
                        out["standard_curve"].append({"quantity": num(vals[0]), "total_peak_area": num(vals[1])})
            elif ws.title == "Band Comparisons":
                measure = None
                for vals in rows:
                    if not vals:
                        continue
                    first = str(vals[0] or "")
                    if first.startswith("Compared by:"):
                        measure = first.split(":", 1)[1].strip()
                        out["band_comparisons"][measure] = []
                        continue
                    if measure is None or first == "Lane A" or not first.startswith("Lane "):
                        continue
                    v = (vals + [None] * 10)[:10]
                    is_pct = measure in ("Band %", "Lane %")
                    out["band_comparisons"][measure].append({
                        "lane_a": first[5:], "band_a": int(str(v[1]).split()[-1]),
                        "lane_b": str(v[2])[5:], "band_b": int(str(v[3]).split()[-1]),
                        "a": pct(v[4]) if is_pct else num(v[4]), "b": pct(v[5]) if is_pct else num(v[5]),
                        "a_over_b": num(v[6]), "a_minus_b": num(v[7]),
                        "percent_change": pct(v[8]), "log2_a_over_b": num(v[9])})
        wb.close()
        return out

    @staticmethod
    def _write_results_csvs(data, csv_path):
        """CSV files from parsed workbook data: <csv_path> = one row per band; plus
        <base>_band_comparisons.csv and <base>_standard_curve.csv when present."""
        import csv
        base = os.path.splitext(csv_path)[0]
        files = []
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Lane", "Band", "Band Intensity", "Band %", "Lane %", "Quantity"])
            for b in data["bands"]:
                w.writerow([b["lane"], b["band"], b["intensity"], b["band_pct"], b["lane_pct"],
                            "" if b["quantity"] is None else b["quantity"]])
        files.append(csv_path)
        if any(data["band_comparisons"].values()):
            p = base + "_band_comparisons.csv"
            with open(p, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["Compared by", "Lane A", "Band A", "Lane B", "Band B", "A", "B",
                            "A / B", "A - B", "% change (A vs B)", "log2(A / B)"])
                for m, rows in data["band_comparisons"].items():
                    for r in rows:
                        w.writerow([m, r["lane_a"], r["band_a"], r["lane_b"], r["band_b"], r["a"], r["b"],
                                    r["a_over_b"], r["a_minus_b"], r["percent_change"], r["log2_a_over_b"]])
            files.append(p)
        if data["standard_curve"]:
            p = base + "_standard_curve.csv"
            with open(p, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["Known Quantity", "Total Peak Area"])
                for r in data["standard_curve"]:
                    w.writerow([r["quantity"], r["total_peak_area"]])
            files.append(p)
        return files

    @staticmethod
    def _read_results_csv(path):
        import csv
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        out = {"file": path, "header": rows[0] if rows else [], "rows": rows[1:]}
        hdr = [h.strip().lower() for h in out["header"]]
        if hdr[:2] == ["lane", "band"]:
            def num(x):
                try:
                    return float(x)
                except (TypeError, ValueError):
                    return None
            out["bands"] = [{"lane": r[0], "band": int(float(r[1])), "intensity": num(r[2]),
                             "band_pct": num(r[3]), "lane_pct": num(r[4]),
                             "quantity": num(r[5]) if len(r) > 5 else None}
                            for r in out["rows"] if len(r) >= 5 and r[1]]
        return out

    def _export_path(self, a, exts, default_ext):
        path = os.path.abspath(os.path.expanduser(str(a.get("path") or "")))
        if not a.get("path"):
            raise ToolError("path is required (where to write the file).")
        if os.path.splitext(path)[1].lower() not in exts:
            path += default_ext
        if not os.path.isdir(os.path.dirname(path)):
            raise ToolError("Folder does not exist: %s" % os.path.dirname(path))
        if os.path.exists(path) and not a.get("overwrite"):
            raise ToolError("%s already exists. Pass overwrite=true to replace it." % path)
        return path

    def t_export_results(self, a):
        fmt = (a.get("format") or "").lower()
        raw = str(a.get("path") or "")
        if not fmt:
            fmt = "csv" if raw.lower().endswith(".csv") else "xlsx"
        if fmt not in ("xlsx", "csv"):
            raise ToolError("format must be 'xlsx' or 'csv'.")
        path = self._export_path(a, (".xlsx",) if fmt == "xlsx" else (".csv",), "." + fmt)
        if fmt == "xlsx":
            xlsx = path
        else:
            import tempfile
            fd, xlsx = tempfile.mkstemp(suffix=".xlsx", prefix="gba_results_")
            os.close(fd)
            os.remove(xlsx)
        include_cmp = a.get("include_comparisons", True)
        state = {}

        def run():
            tw = self._results_window()
            name = self._results_name(tw, a)
            state["name"] = name
            self.file_answers = [(xlsx, "Excel Files (*.xlsx)")]
            tw._export_to_excel_generic(
                tw.current_results_data, name, tw.current_standard_dictionary,
                is_multi_lane_data=tw.is_current_data_multi_lane,
                lane_pil_images=tw.current_lane_pil_images,
                band_comparisons=(tw.current_band_comparisons if include_cmp else None))
            return {"written": os.path.exists(xlsx)}
        res = self.action(run, "export_results", timeout=180,
                          auto_answers=[(r"exported to|Export Error|Could not save", ["OK"])])
        self.file_answers = []
        if res.get("status") != "done":
            return res
        if not os.path.exists(xlsx):
            raise ToolError("The app did not write the Excel file (see the app's message).")
        data = self._parse_results_workbook(xlsx)
        files = [xlsx]
        if fmt == "csv":
            try:
                files = self._write_results_csvs(data, path)
            finally:
                try:
                    os.remove(xlsx)
                except OSError:
                    pass
            data["file"] = path
        lanes = sorted({str(b["lane"]) for b in data["bands"]}, key=lambda s: (len(s), s))
        out = {"status": "done", "format": fmt, "files": files, "analysis_name": state.get("name"),
               "lanes": lanes, "band_count": len(data["bands"]),
               "bands": data["bands"], "lane_totals": data["lane_totals"],
               "standard_curve": data["standard_curve"],
               "band_comparisons": data["band_comparisons"],
               "how_to_read": ("intensity = background-subtracted band volume; band_pct = band / all "
                               "bands of its lane (%); lane_pct = band / whole lane (%); quantity = "
                               "from the standard curve (only when standards were used). Quote these "
                               "numbers from the exported file; use compare_bands for ratios.")}
        if fmt == "xlsx":
            out["sheets"] = list(data["sheets"].keys())
        return out

    def t_read_results_file(self, a):
        path = os.path.abspath(os.path.expanduser(str(a.get("path") or "")))
        if not os.path.isfile(path):
            raise ToolError("File not found: %s" % path)
        ext = os.path.splitext(path)[1].lower()
        if ext == ".xlsx":
            data = self._parse_results_workbook(path)
            if not a.get("include_raw_sheets"):
                data["sheets"] = {k: "%d rows" % len(v) for k, v in data["sheets"].items()}
            return data
        if ext == ".csv":
            return self._read_results_csv(path)
        raise ToolError("Only .xlsx and .csv files exported by Gel Blot Analyzer can be read.")

    # ...................................................................... compare bands
    _MEASURE_KEYS = {"intensity": "intensity", "band_intensity": "intensity", "band_pct": "band_pct",
                     "band%": "band_pct", "lane_pct": "lane_pct", "lane%": "lane_pct",
                     "quantity": "quantity"}

    def t_compare_bands(self, a):
        """Fill the results window's Compare Bands list (the same list the Excel export and
        the Compare Bands window use) and return the computed comparisons."""
        def run():
            tw = self._results_window()
            BCD = self._closure_obj(type(tw)._open_current_band_comparison, "BandComparisonDialog")
            rd = tw.current_results_data
            keys = {str(k): k for k in rd.keys() if (rd.get(k) or {}).get("areas")}
            if not keys:
                raise ToolError("The analysis has no bands to compare.")

            def lane_key(v, what):
                k = keys.get(str(v).replace("Lane", "").strip())
                if k is None:
                    raise ToolError("%s: lane %r is not in the results (lanes: %s)."
                                    % (what, v, ", ".join(sorted(keys, key=lambda s: (len(s), s)))))
                return k

            def band_idx(lk, b, what):
                n = len(rd[lk].get("areas") or [])
                try:
                    b = int(b)
                except (TypeError, ValueError):
                    raise ToolError("%s: band must be a number (1 = top band)." % what)
                if not 1 <= b <= n:
                    raise ToolError("%s: lane %s has %d band(s); band %d does not exist." % (what, lk, n, b))
                return b - 1

            comps = tw.current_band_comparisons
            if a.get("clear"):
                del comps[:]
            added = []

            def add(la, ba, lb, bb):
                key = (str(la), int(ba), str(lb), int(bb))
                if str(la) == str(lb) and ba == bb:
                    return
                if any((str(c[0]), int(c[1]), str(c[2]), int(c[3])) == key for c in comps):
                    return
                comps.append([la, int(ba), lb, int(bb)])
                added.append(key)
            for i, p in enumerate(a.get("pairs") or []):
                if not isinstance(p, dict):
                    raise ToolError("pairs[%d] must be {lane_a, band_a, lane_b, band_b}." % i)
                la = lane_key(p.get("lane_a"), "pairs[%d].lane_a" % i)
                lb = lane_key(p.get("lane_b"), "pairs[%d].lane_b" % i)
                add(la, band_idx(la, p.get("band_a"), "pairs[%d]" % i),
                    lb, band_idx(lb, p.get("band_b"), "pairs[%d]" % i))
            ref = a.get("reference")
            if ref:
                rl = lane_key(ref.get("lane"), "reference.lane")
                rb = band_idx(rl, ref.get("band"), "reference")
                only = {str(x) for x in (a.get("lanes") or [])}
                for lk in keys.values():
                    if only and str(lk) not in only:
                        continue
                    for i in range(len(rd[lk].get("areas") or [])):
                        add(lk, i, rl, rb)
            wl = a.get("within_lane")
            if wl:
                only = {str(x) for x in (a.get("lanes") or [])}
                for lk in keys.values():
                    if only and str(lk) not in only:
                        continue
                    n = len(rd[lk].get("areas") or [])
                    t, r = int(wl.get("target_band", 0)), int(wl.get("reference_band", 0))
                    if 1 <= t <= n and 1 <= r <= n:
                        add(lk, t - 1, lk, r - 1)
            if not comps:
                raise ToolError("No comparisons: give pairs, reference={lane, band} (every band vs "
                                "one band, e.g. a loading control) or within_lane={target_band, "
                                "reference_band}.")
            m = str(a.get("measure") or "all").lower().replace(" ", "_")
            has_q = any((rd[k].get("quantities") or []) for k in keys.values())
            if m == "all":
                measures = ["intensity", "band_pct", "lane_pct"] + (["quantity"] if has_q else [])
            else:
                if m not in self._MEASURE_KEYS:
                    raise ToolError("measure must be intensity, band_pct, lane_pct, quantity or all.")
                measures = [self._MEASURE_KEYS[m]]
                if measures == ["quantity"] and not has_q:
                    raise ToolError("No quantities: run quantify_with_standards first, or compare by "
                                    "intensity / band_pct / lane_pct.")

            def vf(lid, bi, ms):
                return BCD.band_value(rd, lid, bi, ms)
            rows = []
            for c in comps:
                la, ba, lb, bb = c
                row = {"lane_a": str(la), "band_a": int(ba) + 1, "lane_b": str(lb), "band_b": int(bb) + 1}
                for ms in measures:
                    va, vb, ratio, diff, change, log2 = BCD.compute_values(vf, c, ms)
                    row[ms] = {"a": _r4(va), "b": _r4(vb), "a_over_b": _r4(ratio), "a_minus_b": _r4(diff),
                               "percent_change": _r4(change), "log2_a_over_b": _r4(log2)}
                rows.append(row)
            if getattr(tw.parent_app, "latest_band_comparisons", None) is not comps and tw.parent_app is not None:
                tw.parent_app.latest_band_comparisons = comps
            shown = False
            if a.get("show", True):
                old = getattr(self, "_cmp_dialog", None)
                try:
                    if old is not None and _is_valid(old):
                        old.close()
                except RuntimeError:
                    pass
                dlg = BCD(rd, comps, parent=tw, title_suffix=self._results_name(tw, {}))
                if len(measures) == 1:
                    i = dlg.measure_combo.findData(measures[0])
                    if i >= 0:
                        dlg.measure_combo.setCurrentIndex(i)
                dlg.setModal(False)
                dlg.show()
                self._cmp_dialog = dlg
                shown = True
            return {"comparisons": rows, "added": len(added), "total": len(comps),
                    "measures": measures, "shown_in_compare_bands_window": shown,
                    "note": ("Bands are numbered from the top of each lane (1 = top). A/B > 1 means A "
                             "is stronger. These comparisons are also written to the 'Band "
                             "Comparisons' sheet by export_results and listed in the app's Compare "
                             "Bands window.")}
        return self._with_status(self.action(run, "compare_bands", timeout=60))

    # ...................................................................... PDF report
    def t_export_pdf_report(self, a):
        path = self._export_path(a, (".pdf",), ".pdf")

        def run():
            tw = self._results_window()
            self._results_name(tw, a)
            model = a.get("standard_curve_model")
            if model:
                cb = getattr(tw, "model_combo_current", None)
                if cb is None or cb.findText(str(model)) < 0:
                    opts = [cb.itemText(i) for i in range(cb.count())] if cb is not None else []
                    raise ToolError("standard_curve_model must be one of: %s" % ", ".join(opts))
                cb.setCurrentText(str(model))
            self.file_answers = [(path, "PDF Files (*.pdf)")]
            tw._export_current_to_pdf()
            return {"written": os.path.exists(path)}
        res = self.action(run, "export_pdf_report", timeout=300,
                          auto_answers=[(r"report exported to|Report Not Protected|Could not create PDF",
                                         ["OK"])])
        self.file_answers = []
        if res.get("status") != "done":
            return res
        if not os.path.exists(path):
            raise ToolError("The app did not write the PDF report (see the app's message).")
        out = {"status": "done", "path": path, "size_kb": round(os.path.getsize(path) / 1024.0, 1)}
        try:
            import pypdf
            r = pypdf.PdfReader(path)
            out["pages"] = len(r.pages)
            out["protected_against_editing"] = bool(r.is_encrypted)
            if a.get("include_text"):
                if r.is_encrypted:
                    try:
                        r.decrypt("")
                    except Exception:
                        pass
                out["text"] = "\n".join((p.extract_text() or "") for p in r.pages)[:20000]
        except Exception:
            pass
        out["contents"] = ("Analysis parameters, standard curve and fit (when standards were used), "
                           "per-lane band tables with lane images, saturation flags and the annotated "
                           "gel with the densitometry boxes.")
        return out

    # ...................................................................... overlap images
    def _layer_info(self, idx):
        win = self.win
        src = getattr(win, "image%d_original" % idx, None)
        loaded = src is not None and not src.isNull()
        d = {"slot": idx, "loaded": loaded}
        if not loaded:
            return d
        s = float(win._overlay_scale_factor(idx))
        g = win._layer_geom(idx) if hasattr(win, "_layer_geom") else {}
        d.update({"size": [src.width(), src.height()],
                  "placed": hasattr(win, "image%d_position" % idx),
                  "scale_percent": round(s * 100.0, 2),
                  "size_on_canvas": [round(src.width() * s, 1), round(src.height() * s, 1)],
                  "rotation_deg": round(win._layer_rotation_deg(idx), 2),
                  "opacity_percent": getattr(win, "image%d_blend_slider" % idx).value(),
                  "inverted": bool((getattr(win, "image%d_adjustments" % idx, {}) or {}).get("is_inverted")),
                  "crop": list(g.get("crop")) if g.get("crop") else None,
                  "flipped_horizontal": bool(g.get("flip_h")), "flipped_vertical": bool(g.get("flip_v"))})
        if d["placed"]:
            d["position"] = list(getattr(win, "image%d_position" % idx))
            poly = win._layer_polygon_image(idx)
            if poly is not None:
                br = poly.boundingRect()
                d["outline_on_canvas"] = {"x": round(br.x(), 1), "y": round(br.y(), 1),
                                          "width": round(br.width(), 1), "height": round(br.height(), 1)}
        return d

    def _overlay_status(self):
        win = self.win
        out = {"image_1": self._layer_info(1), "image_2": self._layer_info(2),
               "canvas": [win.image.width(), win.image.height()] if win._has_image() else None}
        try:
            for _i in win._layer_ids():
                if _i > 2:
                    out["image_%d" % _i] = self._layer_info(_i)
            out["slots"] = list(win._layer_ids())
            for _i in win._layer_ids():
                key = "image_%d" % _i
                if isinstance(out.get(key), dict):
                    out[key]["display_color"] = win._layer_display_color(_i)
                    lg = (getattr(win, "image%d_adjustments" % _i, None) or {}).get("levels_gamma")
                    if isinstance(lg, dict):
                        out[key]["levels"] = dict(lg)
            out["adjustment_target"] = win.adjustment_context
        except Exception:
            pass
        bs = getattr(win, "blend_slider", None)
        if bs is not None:
            out["global_mixing_percent"] = bs.value()
        return out

    def _layer_canvas_to_layer_rect(self, idx, x, y, w, h):
        """Canvas (image px) rectangle -> bounding rectangle in the layer's own pixels."""
        from PySide6.QtGui import QTransform, QPolygonF
        win = self.win
        src = getattr(win, "image%d_original" % idx)
        s = float(win._overlay_scale_factor(idx))
        pos = getattr(win, "image%d_position" % idx)
        cx = pos[0] + src.width() * s / 2.0
        cy = pos[1] + src.height() * s / 2.0
        t = QTransform()
        t.translate(cx, cy); t.rotate(win._layer_rotation_deg(idx)); t.translate(-cx, -cy)
        t.translate(pos[0], pos[1]); t.scale(s, s)
        inv, ok = t.inverted()
        if not ok:
            raise ToolError("Image %d cannot be mapped (zero size)." % idx)
        r = inv.map(QPolygonF(QRectF(float(x), float(y), float(w), float(h)))).boundingRect()
        return r.x(), r.y(), r.width(), r.height()

    def t_overlay_image(self, a):
        act = str(a.get("action") or "status").lower()
        idx = int(a.get("slot") or (2 if act == "load_file" else 1))
        if act == "add_file":
            return self._overlay_add_file(a)
        if act == "line_up":
            return self._overlay_line_up(a)
        _ids = tuple(self.gui(lambda: tuple(self.win._layer_ids())))
        if idx not in _ids and not (idx in (1, 2)):
            raise ToolError("slot must be one of %s (Image 1 = base, Image 2, Image 3 ...)." % (list(_ids),))
        path = None
        if act == "load_file":
            path = os.path.abspath(os.path.expanduser(str(a.get("path") or "")))
            if not os.path.isfile(path):
                raise ToolError("File not found: %s" % path)
            if idx != 2:
                raise ToolError("Files load into Image 2. To use a file as Image 1: open_image(it), "
                                "overlay_image(action='copy_current', slot=1), then open the other image.")

        def need_loaded():
            src = getattr(self.win, "image%d_original" % idx, None)
            if src is None or src.isNull():
                raise ToolError("Image %d is empty: use action='copy_current' (or 'load_file' for "
                                "slot 2) first." % idx)

        def need_placed():
            need_loaded()
            if not hasattr(self.win, "image%d_position" % idx):
                raise ToolError("Image %d is not placed on the canvas: use action='place' first." % idx)

        def run():
            win = self.win
            if act != "status" and not win._has_image():
                raise ToolError("Open an image first.")
            msg = None
            if act == "status":
                return self._overlay_status()
            if act == "copy_current":
                getattr(win, "save_image%d" % idx)()
                msg = "The current image is now held in Image %d. Open the other image, then place it." % idx
            elif act == "load_file":
                self.file_answers = [(path, _IMAGE_EXT_FILTERS.get(os.path.splitext(path)[1].lower(), ""))]
                win.load_overlay_image()
                self.file_answers = []
                cbx = getattr(win, "adjustment_context_combo", None)
                if cbx is not None:
                    cbx.setCurrentText("Main Image")
                win.is_in_dedicated_edit_mode = False
            elif act == "target":
                # the Image and Contrast / Transform tools act on this image (Adjustment Target)
                need_loaded()
                cbx = win.adjustment_context_combo
                if idx >= cbx.count() or not cbx.model().item(idx).isEnabled():
                    raise ToolError("Image %d cannot be the Adjustment Target now (not on the canvas)." % idx)
                cbx.setCurrentIndex(idx)
                msg = "Adjustment Target: %s. adjust_levels and image_operation now act on it." % cbx.currentText()
            elif act == "place" and idx > 2:
                need_loaded()
                x = a.get("x"); y = a.get("y")
                lx = getattr(win, "image%d_left_slider" % idx).value() if x is None else x
                ly = getattr(win, "image%d_top_slider" % idx).value() if y is None else y
                win.save_state()
                win._set_layer_position(idx, (float(lx), float(ly)))
                win._ensure_layer_preview(idx)
                win._update_overlay_size_labels()
            elif act == "place":
                need_loaded()
                ann = getattr(win, "image%d_annotations" % idx, None)
                if isinstance(ann, dict):
                    inc = a.get("include_labels") or []
                    valid = {"custom", "shapes", "lr", "top"}
                    bad = [x for x in inc if x not in valid]
                    if bad:
                        raise ToolError("include_labels may contain: custom, shapes, lr, top.")
                    ann["include"] = set(inc)
                    # no question dialog; labels asked for are brought (as on Place in the app)
                    ann["serial"] = -1 if inc else getattr(win, "_image_load_serial", 0)
                win._update_overlay_slider_ranges()
                x = a.get("x"); y = a.get("y")
                lx = getattr(win, "image%d_left_slider" % idx).value() if x is None else x
                ly = getattr(win, "image%d_top_slider" % idx).value() if y is None else y
                win.save_state()
                setattr(win, "image%d_position" % idx, (int(lx), int(ly)))
                win._set_layer_position(idx, (lx, ly))
                try:
                    win._update_overlay_size_labels()
                    if win._materialize_layer_annotations(idx):
                        win.save_state()
                except Exception:
                    pass
                if idx == 1 and getattr(win, "_image1_shadows_master", False):
                    msg = ("Image 1 is a copy of the image that is open now, so it REPLACES it on the "
                           "canvas (the original is not drawn twice). To put two different images "
                           "together: copy_current, then open_image(the other image), then place.")
                win._update_overlay_size_labels()
            elif act == "auto_overlap":
                need_placed()
                res = win.auto_overlap_layer(idx)
                self._last_auto_overlap_diag = getattr(win, "_auto_overlap_diag", None)
                if not res:
                    raise ToolError("Image %d could not be matched to the image underneath." % idx)
                msg = "Auto Overlap: %s (Image %d at %.2f%%, turned %.1f°)" % (
                    res["method"], idx, res["resize_percent"], res.get("rotation_deg", 0.0))
                self._last_auto_overlap = res
            elif act == "set":
                need_loaded()
                win.save_state()
                if a.get("scale_percent") is not None:
                    sp = max(1.0, min(1000.0, float(a["scale_percent"])))
                    sl = getattr(win, "image%d_resize_slider" % idx)
                    v = int(round(sp * win.OVERLAY_RESIZE_STEPS_PER_PERCENT))
                    if v > sl.maximum() or v < sl.minimum():
                        sl.setRange(min(sl.minimum(), v), max(sl.maximum(), v))
                    sl.setValue(v)
                    win._update_overlay_slider_ranges()
                if a.get("rotation_deg") is not None:
                    rv = int(round(max(-180.0, min(180.0, float(a["rotation_deg"]))) * 10))
                    getattr(win, "image%d_rotation_slider" % idx).setValue(rv)
                if a.get("opacity_percent") is not None:
                    getattr(win, "image%d_blend_slider" % idx).setValue(int(max(0, min(100, float(a["opacity_percent"])))))
                if a.get("global_mixing_percent") is not None and getattr(win, "blend_slider", None) is not None:
                    win.blend_slider.setValue(int(max(0, min(100, float(a["global_mixing_percent"])))))
                if a.get("invert") is not None:
                    adj = getattr(win, "image%d_adjustments" % idx)
                    adj["is_inverted"] = bool(a["invert"])
                    try:
                        win._update_overlay_preview(idx)
                    except Exception:
                        pass
                if a.get("color") is not None or any(a.get(k) is not None for k in
                                                     ("black_point", "white_point", "gamma")):
                    adj = getattr(win, "image%d_adjustments" % idx)
                    if a.get("color") is not None:
                        col = str(a["color"]).lower()
                        import gba_overlay as _GO
                        if col not in ("original", "none") and col not in _GO.CHANNEL_RGB:
                            raise ToolError("color must be original or one of: %s." % ", ".join(_GO.CHANNEL_RGB))
                        cm = dict(adj.get("channel_mixer") or {})
                        cm["color"] = "original" if col == "none" else col
                        for k_ in ("bands", "color_gain"):
                            cm.pop(k_, None)
                        adj["channel_mixer"] = cm
                    if any(a.get(k) is not None for k in ("black_point", "white_point", "gamma")):
                        mx = int(win._level_max_for_image(getattr(win, "image%d_original" % idx)))
                        lg = dict(adj.get("levels_gamma") or {"black_point": 0, "white_point": mx, "gamma": 100})
                        if a.get("black_point") is not None:
                            lg["black_point"] = int(a["black_point"])
                        if a.get("white_point") is not None:
                            lg["white_point"] = int(a["white_point"])
                        if a.get("gamma") is not None:
                            lg["gamma"] = int(round(float(a["gamma"]) * 100))
                        lg["black_point"] = max(0, min(mx - 1, int(lg.get("black_point", 0))))
                        lg["white_point"] = max(lg["black_point"] + 1, min(mx, int(lg.get("white_point", mx))))
                        adj["levels_gamma"] = lg
                    win._update_overlay_preview(idx)
                    win._overlay_content_cache = {}
                    try:
                        cbx = win.adjustment_context_combo
                        if win._context_layer_idx(cbx.currentText()) == idx:
                            win._load_adjustments_to_ui(cbx.currentText())
                    except Exception:
                        pass
                if a.get("x") is not None or a.get("y") is not None:
                    need_placed()
                    cur = getattr(win, "image%d_position" % idx)
                    win._set_layer_position(idx, (cur[0] if a.get("x") is None else float(a["x"]),
                                                  cur[1] if a.get("y") is None else float(a["y"])))
                win.is_modified = True
            elif act == "crop":
                need_placed()
                try:
                    x, y, w, h = (float(a[k]) for k in ("x", "y", "width", "height"))
                except (KeyError, TypeError, ValueError):
                    raise ToolError("crop needs x, y, width, height (canvas IMAGE coordinates).")
                lx, ly, lw, lh = self._layer_canvas_to_layer_rect(idx, x, y, w, h)
                if not win.crop_layer_to_rect(idx, lx, ly, lw, lh):
                    raise ToolError("Nothing to crop: the rectangle must overlap Image %d (see "
                                    "overlay_image action='status' -> outline_on_canvas)." % idx)
                msg = "Only the visible part changed; 'uncrop' brings the whole copied image back."
            elif act == "uncrop":
                need_loaded()
                if not win.reset_layer_crop(idx):
                    msg = "Image %d was not cropped." % idx
            elif act in ("flip_horizontal", "flip_vertical"):
                need_loaded()
                win.flip_layer(idx, act == "flip_horizontal")
            elif act == "remove":
                win._remove_layer(idx)
                msg = "Taken off the canvas but kept in the slot: action='place' puts it back."
            elif act == "reset":
                win._clear_layer(idx)
            elif act == "rasterize":
                win.finalize_combined_image()
                msg = ("Placed images are now merged into one image (one Undo reverts it). Not needed "
                       "for saving, exporting or analysis.")
            else:
                raise ToolError("action must be status, copy_current, load_file, add_file, place, target, "
                                "set, auto_overlap, line_up, crop, uncrop, flip_horizontal, flip_vertical, "
                                "remove, reset or rasterize.")
            win.update_live_view()
            out = self._overlay_status()
            out["action"] = act
            if msg:
                out["note"] = msg
            return out
        if act == "status":
            return self.gui(run)
        res = self.action(run, "overlay_image", timeout=120, auto_ok_info=True)
        self.file_answers = []
        return self._with_status(res)

    def _overlay_add_file(self, a):
        """overlay_image(action='add_file'): one more image on the canvas as its own layer
        (Image 2, then Image 3, 4 ...), beside the others or on top."""
        path = os.path.abspath(os.path.expanduser(str(a.get("path") or "")))
        if not os.path.isfile(path):
            raise ToolError("File not found: %s" % path)
        side = str(a.get("placement") or "right").lower()
        side = {"below": "bottom", "above": "top"}.get(side, side)
        if side not in ("right", "left", "top", "bottom", "overlap"):
            raise ToolError("placement must be right, left, below, above or overlap.")

        def run():
            win = self.win
            if not win._has_image():
                raise ToolError("Open an image first (open_image), then add the others.")
            q = win._load_tiff_preserve_depth(path) if path.lower().endswith((".tif", ".tiff")) else QImage(path)
            if q is None or q.isNull():
                raise ToolError("Could not read %s." % path)
            old = getattr(win, "_ask_third_image", None)
            win._ask_third_image = lambda *x, **k: "layer"
            try:
                ok = win._paste_as_layer(q, side, src_path=path)
            finally:
                if old is None:
                    try:
                        del win._ask_third_image
                    except AttributeError:
                        pass
                else:
                    win._ask_third_image = old
            if not ok:
                raise ToolError("The image could not be added.")
            win.update_live_view()
            out = self._overlay_status()
            out["action"] = "add_file"
            out["note"] = "Added as Image %d (its own layer)." % max(win._layer_ids())
            return out
        res = self.action(run, "overlay_image", timeout=120, auto_ok_info=True)
        return self._with_status(res)

    def _overlay_line_up(self, a):
        """overlay_image(action='line_up'): Line Up by MW Marker on the canvas images (the main
        window's button): straighten, crop to the gels, match ladder sizes, line up; the result
        comes back to the canvas as separate images (open_in_gba) unless keep_window=true."""
        opts = self._mio_line_up_opts(a)

        def run():
            win = self.win
            if not win._has_image():
                raise ToolError("Open an image first.")
            dlg = win.open_multi_image_overlay()
            if sum(1 for r in dlg.rows if r["show"]) < 2:
                raise ToolError("Line Up needs two or more images on the canvas (overlay_image "
                                "action='add_file').")
            self._mio_apply_line_up_opts(dlg, opts)
            dlg._line_up(wait=True)
            out = {"action": "line_up", "images": self._mio_rows(dlg)}
            if not a.get("keep_window"):
                win.is_modified = False if self.autonomous() else win.is_modified
                dlg._open_as_layers()
                dlg.close()
                out.update(self._overlay_status())
                out["note"] = "Lined up and back on the canvas as separate images."
            else:
                out["note"] = "Lined up in Multi-Image Overlay (multi_image_overlay to continue)."
            return out
        res = self.action(run, "overlay_image", timeout=600, auto_ok_info=True)
        return self._with_status(res)

    # ...................................................................... multi-image overlay
    def _mio(self, must=True):
        d = getattr(self.win, "_multi_overlay_dlg", None)
        try:
            if d is not None and d.isVisible():
                return d
        except RuntimeError:
            pass
        if must:
            raise ToolError("Multi-Image Overlay is not open: multi_image_overlay(action='open').")
        return None

    @staticmethod
    def _mio_line_up_opts(a):
        return {k: (None if a.get(k) is None else bool(a.get(k))) for k in ("straighten", "crop", "match_sizes")}

    @staticmethod
    def _mio_apply_line_up_opts(dlg, opts):
        for k, cb in (("straighten", dlg.arr_level), ("crop", dlg.arr_crop), ("match_sizes", dlg.arr_size)):
            if opts.get(k) is not None:
                cb.setChecked(bool(opts[k]))

    def _mio_rows(self, dlg):
        out = []
        for i, r in enumerate(dlg.rows):
            fp = dlg._footprint(r)
            out.append({"index": i + 1, "name": r.get("name"), "shown": bool(r.get("show")),
                        "reference": i == 0, "status": dlg._status_text(r) if hasattr(dlg, "_status_text") else r.get("status"),
                        "color": r.get("color"), "opacity_percent": r.get("opacity"),
                        "brightness_percent": r.get("gain"), "inverted": bool(r.get("inverted")),
                        "levels": None if not r.get("lv") else [round(float(v), 4) for v in r["lv"]],
                        "x": round(float(r["cx"]), 1), "y": round(float(r["cy"]), 1),
                        "scale_percent": round(100.0 * float(r["s"]), 2),
                        "rotation_deg": round(float(r["th"]) + 90.0 * int(r.get("q", 0)), 2),
                        "cropped": r.get("crop") is not None,
                        "box_on_picture": [round(float(v), 1) for v in fp]})
        return out

    def t_multi_image_overlay(self, a):
        act = str(a.get("action") or "status").lower()
        paths = [os.path.abspath(os.path.expanduser(str(p))) for p in (a.get("paths") or [])]
        for p in paths:
            if not os.path.isfile(p):
                raise ToolError("File not found: %s" % p)
        idx = a.get("index")
        opts = self._mio_line_up_opts(a)

        def row_of(dlg):
            if idx is None:
                raise ToolError("index (1 = the Reference, 2, 3 ...) is needed for '%s'." % act)
            i = int(idx) - 1
            if not 0 <= i < len(dlg.rows):
                raise ToolError("index must be 1 to %d." % len(dlg.rows))
            return i

        def run():
            win = self.win
            msg = None
            if act == "open":
                dlg = win.open_multi_image_overlay()
                if a.get("from_canvas") is False:
                    while dlg.rows:
                        dlg.select(0); dlg._remove_selected()
                if paths:
                    dlg._add_paths(paths)
                dlg._undo.clear()
            else:
                dlg = self._mio(must=(act != "status"))
                if dlg is None:
                    return {"open": False}
            # the assistant decides when the main window shows the picture (open_in_gba); the
            # window's own question about the main window is never shown to it
            dlg._ai_driven = True
            if act in ("status", "open"):
                pass
            elif act == "add":
                if not paths:
                    raise ToolError("paths are needed.")
                dlg._add_paths(paths)
            elif act == "line_up":
                self._mio_apply_line_up_opts(dlg, opts)
                dlg._line_up(wait=True)
            elif act == "auto_overlap":
                dlg._auto_align(wait=True)
            elif act == "crop_to_gels":
                n = dlg._crop_to_gels()
                msg = "%d image(s) cropped to their gels." % n
            elif act in ("straighten", "remove", "make_reference", "set", "reset_levels", "optimize_levels",
                         "rotate_left", "rotate_right", "flip_horizontal", "flip_vertical", "uncrop", "crop"):
                i = row_of(dlg)
                dlg.select(i)
                if act == "straighten":
                    dlg._auto_straighten()
                elif act == "remove":
                    dlg._remove_selected()
                elif act == "make_reference":
                    dlg._make_reference()
                elif act == "reset_levels":
                    dlg._reset_levels()
                elif act == "optimize_levels":
                    dlg._optimize_levels()
                elif act in ("rotate_left", "rotate_right"):
                    dlg._rotate90(-1 if act == "rotate_left" else 1)
                elif act in ("flip_horizontal", "flip_vertical"):
                    dlg._flip(act == "flip_horizontal")
                elif act == "uncrop":
                    dlg._uncrop()
                elif act == "crop":
                    try:
                        r = QRectF(float(a["x"]), float(a["y"]), float(a["width"]), float(a["height"]))
                    except (KeyError, TypeError, ValueError):
                        raise ToolError("crop needs x, y, width, height on the picture (see box_on_picture).")
                    dlg._crop_selected((r.left(), r.top(), r.right(), r.bottom()))
                else:     # set
                    row = dlg.rows[i]
                    if a.get("color") is not None:
                        import gba_overlay as _GO
                        col = str(a["color"]).lower()
                        if col != "original" and col not in _GO.CHANNEL_RGB:
                            raise ToolError("color must be original or one of: %s." % ", ".join(_GO.CHANNEL_RGB))
                        dlg._set(i, "color", col)
                    for k_, key in (("opacity_percent", "opacity"), ("brightness_percent", "gain")):
                        if a.get(k_) is not None:
                            dlg._set(i, key, int(max(0, min(400, float(a[k_])))))
                    if a.get("invert") is not None:
                        dlg._set(i, "inverted", bool(a["invert"]))
                    if a.get("shown") is not None:
                        dlg._set(i, "show", bool(a["shown"]))
                    if any(a.get(k) is not None for k in ("black_point", "white_point", "gamma")):
                        lo, hi, gm = row.get("lv") or (0.0, 1.0, 1.0)
                        lo = lo if a.get("black_point") is None else float(a["black_point"])
                        hi = hi if a.get("white_point") is None else float(a["white_point"])
                        gm = gm if a.get("gamma") is None else float(a["gamma"])
                        if not (0.0 <= lo < hi <= 1.0):
                            raise ToolError("black_point and white_point are fractions 0..1 of the image's "
                                            "range, black_point < white_point.")
                        dlg._set(i, "lv", (lo, hi, max(0.1, min(5.0, gm))))
                    geo = {k: a.get(k) for k in ("x", "y", "scale_percent", "rotation_deg")}
                    if any(v is not None for v in geo.values()):
                        dlg._push_undo()
                        if geo["x"] is not None:
                            row["cx"] = float(geo["x"])
                        if geo["y"] is not None:
                            row["cy"] = float(geo["y"])
                        if geo["scale_percent"] is not None:
                            row["s"] = max(0.01, float(geo["scale_percent"]) / 100.0)
                        if geo["rotation_deg"] is not None:
                            row["th"] = float(geo["rotation_deg"]); row["q"] = 0
                        dlg._update_matrix(row)
                    dlg._after_change()
                    dlg._refresh_all(select=i)
            elif act == "fit_all":
                dlg._master_uncrop()
            elif act == "undo":
                dlg._do_undo()
            elif act == "redo":
                dlg._do_redo()
            elif act == "save":
                raise ToolError("The Multi-Image Overlay window has no Save: call "
                                "multi_image_overlay(action='open_in_gba'), then save_image(path).")
            elif act == "open_in_gba":
                mode = str(a.get("mode") or "separate").lower()
                if self.autonomous():
                    win.is_modified = False
                if mode == "separate":
                    ok = dlg._open_as_layers()
                elif mode == "merged":
                    ok = dlg._open_in_app(ask=False)
                else:
                    raise ToolError("mode must be separate (each image its own layer) or merged.")
                if not ok:
                    raise ToolError("Not opened (cancelled or nothing shown).")
                dlg.close()
                out = self._overlay_status()
                out["action"] = act
                out["note"] = ("Opened in the main window as Image 1, Image 2 ... (overlay_image to "
                               "edit each)." if mode == "separate" else "Opened as one picture.")
                return out
            elif act == "close":
                dlg.close()
                return {"open": False, "action": "close"}
            else:
                raise ToolError("action must be open, status, add, set, straighten, crop, uncrop, crop_to_gels, "
                                "line_up, auto_overlap, make_reference, remove, reset_levels, optimize_levels, "
                                "rotate_left, rotate_right, flip_horizontal, flip_vertical, fit_all, undo, redo, "
                                "save, open_in_gba or close.")
            F = dlg._frame()
            out = {"open": True, "action": act, "images": self._mio_rows(dlg),
                   "picture_size": None if F is None else [int(round(F[2] - F[0])), int(round(F[3] - F[1]))],
                   "fit_all": dlg.master.get("crop") is None}
            if msg:
                out["note"] = msg
            return out
        if act == "status":
            return self.gui(run)
        res = self.action(run, "multi_image_overlay", timeout=600, auto_ok_info=True)
        return self._with_status(res)

    # ...................................................................... tables
    def t_edit_table(self, a):
        def run():
            win = self.win
            shapes = getattr(win, "custom_shapes", []) or []
            try:
                index = int(a.get("index"))
            except (TypeError, ValueError):
                index = None
            if index is None:
                tables = [i for i, s in enumerate(shapes) if s.get("table")]
                if len(tables) == 1:
                    index = tables[0]
                else:
                    raise ToolError("index is required (the table's shape index from get_annotations; "
                                    "tables found: %s)." % (tables or "none"))
            if not (0 <= index < len(shapes)) or not shapes[index].get("table"):
                raise ToolError("Shape %s is not a table (see get_annotations -> shapes with 'table')." % index)
            base = shapes[index]
            st = win._table_settings_from_shape(base)
            if a.get("cells") is not None:
                cells = a["cells"]
                if not isinstance(cells, list) or not cells or not all(isinstance(r, list) for r in cells):
                    raise ToolError("cells must be a list of rows, each a list of strings.")
                st["cells"] = [["" if c is None else str(c) for c in r] for r in cells]
            for upd in (a.get("set_cells") or []):
                try:
                    r, c = int(upd["row"]) - 1, int(upd["col"]) - 1
                    while len(st["cells"]) <= r:
                        st["cells"].append([""] * len(st["cells"][0]))
                    row = st["cells"][r]
                    while len(row) <= c:
                        row.append("")
                    row[c] = "" if upd.get("text") is None else str(upd["text"])
                except (KeyError, TypeError, ValueError):
                    raise ToolError("set_cells entries need row, col (1-based) and text.")
            nc = max(len(r) for r in st["cells"])
            st["cells"] = [r + [""] * (nc - len(r)) for r in st["cells"]]
            if a.get("cells") is not None:
                # New grid: let the columns/rows be laid out again unless sizes are given.
                for k in ("col_w", "row_h"):
                    st.pop(k, None)
                if a.get("merge") is None:
                    st.pop("spans", None)
                if st.get("width_mode") == "keep":
                    st["width_mode"] = None
            fmt_keys = ("bold", "italic", "bold_rows", "bold_columns", "underline_rows", "italic_rows",
                        "bold_first_row", "bold_first_col")
            new = self._table_settings_from_args(a, st["cells"], keep_fmt=not any(k in a for k in fmt_keys),
                                                 base=st)
            shape = win._table_build_shape(new, base)
            ox, oy, ow, oh = (float(v) for v in base["rect"])
            x, y, w, h = (float(v) for v in shape["rect"])
            if a.get("y") is None:
                # A table ABOVE the gel (the default place) grows upward, away from the lane
                # labels under it: keep its bottom edge. Elsewhere the top edge is kept.
                try:
                    _cl, _cr, ct, _cb = win._measure_transparent_margins()
                except Exception:
                    ct = 0
                if oy + oh <= float(ct) + 1.0 and abs(h - oh) > 0.5:
                    y = oy + oh - h
            else:
                y = float(a["y"])
            if a.get("x") is not None:
                x = float(a["x"])
            shape["rect"] = (x, y, w, h)
            pad_top = int(math.ceil(2.0 - y)) if y < 2.0 else 0
            pad_left = int(math.ceil(2.0 - x)) if x < 2.0 else 0
            if a.get("convert_to_items"):
                t_markers, t_shapes = win._table_expand(shape)
                del win.custom_shapes[index]
                m0 = len(win.custom_markers); s0 = len(win.custom_shapes)
                win.custom_markers.extend(t_markers); win.custom_shapes.extend(t_shapes)
                info = {"converted": True, "text_indices": list(range(m0, m0 + len(t_markers))),
                        "shape_indices": list(range(s0, s0 + len(t_shapes)))}
            else:
                win.custom_shapes[index] = shape
                info = {"shape_index": index, "rows": len(shape["table"]["cells"]),
                        "columns": len(shape["table"]["cells"][0])}
            if pad_top or pad_left:
                # Make room instead of leaving the table off the canvas (same as Transform ▸
                # Padding: every label and shape moves with the gel). Part of this undo step.
                cl, cr, ct, cb = (int(v) for v in win._measure_transparent_margins())
                prev = getattr(win, "_suppress_state_save", False)
                win._suppress_state_save = True
                try:
                    for wdg, v in ((win.left_padding_input, cl + pad_left), (win.right_padding_input, cr),
                                   (win.top_padding_input, ct + pad_top), (win.bottom_padding_input, cb)):
                        wdg.setText(str(int(v)))
                    win.finalize_image()
                finally:
                    win._suppress_state_save = prev
                info["padding_added"] = {"top": pad_top, "left": pad_left}
            if not a.get("convert_to_items"):
                x, y, w, h = win.custom_shapes[index]["rect"]
                info["rect"] = {"x": round(x, 1), "y": round(y, 1), "width": round(w, 1), "height": round(h, 1)}
            win.save_state()
            win.is_modified = True
            win.update_live_view()
            return info
        return self._with_status(self.action(run, "edit_table"))

    def t_add_results_table(self, a):
        """A table of densitometry numbers drawn on the figure (e.g. under the gel)."""
        measure = self._MEASURE_KEYS.get(str(a.get("measure") or "band_pct").lower().replace(" ", "_"))
        if measure is None:
            raise ToolError("measure must be intensity, band_pct, lane_pct or quantity.")
        decimals = int(a.get("decimals") if a.get("decimals") is not None else (1 if measure != "intensity" else 0))

        def build():
            win = self.win
            areas = getattr(win, "latest_multi_lane_peak_areas", {}) or {}
            if not areas:
                raise ToolError("There are no densitometry results yet (auto_analyze_gel first).")
            qty = getattr(win, "latest_multi_lane_calculated_quantities", {}) or {}
            lanes = [k for k in sorted(areas, key=lambda k: (len(str(k)), str(k))) if areas.get(k)]
            if a.get("lanes"):
                want = {str(x) for x in a["lanes"]}
                lanes = [k for k in lanes if str(k) in want]
            nb = max(len(areas[k]) for k in lanes) if lanes else 0
            if a.get("bands"):
                band_rows = [int(b) for b in a["bands"] if 1 <= int(b) <= nb]
            else:
                band_rows = list(range(1, nb + 1))
            unit = {"intensity": "", "band_pct": "%", "lane_pct": "%", "quantity": ""}[measure]
            header = [str(a.get("corner_label") or {"intensity": "Intensity", "band_pct": "Band %",
                                                      "lane_pct": "Lane %", "quantity": "Quantity"}[measure])]
            header += [str(k) for k in lanes]
            rows = [header]
            for b in band_rows:
                row = ["Band %d" % b]
                for k in lanes:
                    ar = areas[k]
                    if b > len(ar):
                        row.append("")
                        continue
                    if measure == "intensity":
                        v = ar[b - 1]
                    elif measure == "band_pct":
                        tot = float(sum(ar)); v = 100.0 * ar[b - 1] / tot if tot else None
                    elif measure == "lane_pct":
                        tw = getattr(win, "table_window_instance", None)
                        li = None
                        try:
                            TW = type(tw) if tw is not None else None
                            if TW is not None:
                                li = TW._lane_intensity_of(tw.current_results_data.get(k) or {})
                        except Exception:
                            li = None
                        v = 100.0 * ar[b - 1] / li if li else None
                    else:
                        q = qty.get(k) or []
                        v = q[b - 1] if b - 1 < len(q) else None
                    row.append("" if v is None else ("%.*f%s" % (decimals, float(v), unit)))
                rows.append(row)
            return rows
        if measure == "lane_pct":
            self.gui(lambda: self._results_window())
        rows = self.gui(build)
        args = {k: v for k, v in a.items() if k not in ("measure", "decimals", "lanes", "bands", "corner_label")}
        args["cells"] = rows
        args.setdefault("bold_first_row", True)
        args.setdefault("first_column_is_labels", True)
        args.setdefault("column_widths_mode", "fit")
        if args.get("y") is None and args.get("x") is None:
            def below():
                win = self.win
                l, r, t, b = (int(v) for v in win._measure_transparent_margins())
                return win.image.height() - b + 10
            args["y"] = self.gui(below)
            args["auto_pad"] = False
        res = self.t_add_table(args)
        if isinstance(res, dict):
            res["table_cells"] = rows
            rect = ((res.get("result") or {}).get("rect") or {})
            if rect and a.get("y") is None:
                def grow():
                    win = self.win
                    need = int(math.ceil(rect["y"] + rect["height"] + 6 - win.image.height()))
                    if need <= 0:
                        return 0
                    cl, cr, ct, cb = (int(v) for v in win._measure_transparent_margins())
                    for w, v in ((win.left_padding_input, cl), (win.right_padding_input, cr),
                                 (win.top_padding_input, ct), (win.bottom_padding_input, cb + need)):
                        w.setText(str(v))
                    win.finalize_image()
                    return need
                added = self.action(grow, "add_results_table_padding", timeout=60).get("result")
                if added:
                    res["bottom_padding_added"] = added
        return res

    # ...................................................................... guide
    def t_get_workflow_guide(self, a):
        topic = (a.get("task") or "overview").lower()
        return {"task": topic, "guide": S.WORKFLOW_GUIDES.get(topic, S.WORKFLOW_GUIDES["overview"]),
                "topics": sorted(S.WORKFLOW_GUIDES)}

    # ---- helpers ----------------------------------------------------------------------
    def _settle(self, res, max_s=2.5):
        """After a dialog was answered, let the action that was waiting on it continue and
        report what happened next: it finished, or it opened another dialog."""
        before = set()
        try:
            before = {d["window_id"] for d in self.gui(self._modal_probe, timeout=3)}
        except ToolError:
            pass
        waiting = [j for j in self._inflight.values() if not j.event.is_set()]
        deadline = time.time() + (max_s if waiting else 0.3)
        while time.time() < deadline:
            time.sleep(0.12)
            if waiting and all(j.event.is_set() for j in waiting):
                break
            try:
                modal = [d for d in self.gui(self._modal_probe, timeout=2) if d["window_id"] not in before]
            except ToolError:
                continue
            if modal:
                res["next_dialog"] = modal[0]
                res["note"] = "Another dialog opened — answer it next."
                break
        bg = self._collect_background()
        if bg:
            res["finished_in_background"] = bg

    def autonomous(self):
        """Full control (the default): the AI works on its own. No tool stops to ask the user --
        each takes the best estimate, does the job, and reports what it assumed."""
        return self.settings.get("permission", "full") != "view"

    _ASK_REWRITES = (
        ("STOP AND ASK THE USER (do not answer it yourself): ", "DECIDED AUTOMATICALLY (Full control): "),
        ("ASK THE USER to confirm", "Tell the user in your final answer so they can check"),
        ("ASK THE USER which", "Tell the user in your final answer which"),
        ("ASK THE USER how many", "Tell the user in your final answer how many"),
        ("ASK THE USER: ", "FOR YOUR FINAL ANSWER (do not stop to ask): "),
        ("ASK THE USER", "Tell the user in your final answer"),
        ("ask the user for the amount in each lane", "report that the amounts are needed to quantify"),
        ("ask the user which lane", "report which lane is uncertain"),
        ("ASK THE USER those questions before quantifying", "note them for your final answer and continue"),
    )

    def _no_questions(self, obj):
        if isinstance(obj, str):
            for a_, b_ in self._ASK_REWRITES:
                obj = obj.replace(a_, b_)
            return obj
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k == "questions_for_user":
                    k = "assumptions_to_report"
                elif k == "question_for_user":
                    k = "note_for_user"
                out[k] = self._no_questions(v)
            return out
        if isinstance(obj, list):
            return [self._no_questions(v) for v in obj]
        return obj

    def _with_status(self, res):
        if self.autonomous() and isinstance(res, dict):
            res = self._no_questions(res)
        try:
            def snap():
                win = self.win
                d = {"status_bar": win.statusBar().currentMessage()}
                ms = getattr(win, "mode_status_label", None)
                if ms is not None and ms.text():
                    d["armed_tool"] = ms.text()
                return d
            res.update(self.gui(snap, timeout=3))
        except ToolError:
            pass
        return res


# =============================================================================================
# HTTP / MCP endpoint
# =============================================================================================
_LOCAL_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")


OPENAPI_VERSION = "3.2.1"           # served at /openapi.json; ?version=3.1 gives a 3.1.0 document
OPENAPI_LEGACY_VERSION = "3.1.0"

# Tool groups -> OpenAPI tags. 3.2 tags nest (parent) and carry a kind/summary, so tool
# browsers (Swagger UI, Scalar, Open WebUI...) show the tools in the same groups as the guide.
_TAG_TREE = [
    ("Analysis", None, "Smart gel analysis, results, comparisons and reports"),
    ("Smart analysis", "Analysis", "Inspect, fix polarity, label the ladder, analyse the gel, standards"),
    ("Results & reports", "Analysis", "Exported Excel/CSV results, Compare Bands, PDF report"),
    ("Manual quantification", "Analysis", "Lane regions and densitometry, set manually"),
    ("Figure", None, "Image, annotations, tables and overlapping images"),
    ("Image", "Figure", "Open, save, export, adjust, crop, pad"),
    ("Annotate", "Figure", "MW markers, text, shapes, tables"),
    ("Overlap", "Figure", "Combine and overlay images (layers)"),
    ("App control", None, "Status, screenshots and every control, menu and dialog"),
    ("Look", "App control", "Status, annotations, results, screenshots, windows"),
    ("Controls", "App control", "Buttons, sliders, tabs, menus, keys"),
    ("Viewer", "App control", "Clicks, drags and zoom on the image viewer"),
    ("Dialogs", "App control", "Answer dialogs and file choosers, wait"),
]
_TOOL_TAG = {}
for _tag, _names in {
    "Smart analysis": ("inspect_gel", "fix_band_polarity", "label_mw_ladder", "auto_analyze_gel",
                       "quantify_with_standards", "get_workflow_guide"),
    "Results & reports": ("export_results", "read_results_file", "compare_bands", "export_pdf_report",
                          "get_analysis_results"),
    "Manual quantification": ("define_lane_regions", "analyze_lanes", "read_table"),
    "Image": ("open_image", "save_image", "export_pptx", "image_operation", "adjust_levels", "crop",
              "set_padding", "history"),
    "Annotate": ("set_marker_preset", "place_markers", "add_text", "add_shape", "add_table", "edit_table",
                 "add_results_table", "remove_custom_items"),
    "Overlap": ("combine_images", "overlay_image", "multi_image_overlay"),
    "Look": ("get_status", "get_annotations", "screenshot", "list_windows"),
    "Controls": ("list_controls", "set_control", "click_control", "select_tab", "list_menu_actions",
                 "trigger_menu_action", "press_keys"),
    "Viewer": ("viewer_click", "viewer_drag", "set_view"),
    "Dialogs": ("respond_to_dialog", "close_window", "answer_file_dialog", "wait"),
}.items():
    for _n in _names:
        _TOOL_TAG[_n] = _tag


def _openapi_components():
    return {
        "securitySchemes": {"bearer": {
            "type": "http", "scheme": "bearer",
            "description": "The connection token from Settings ▸ AI Assistant Control "
                           "(~/.gel_blot_analyzer/ai_control.json). Local connections only."}},
        "schemas": {
            "ToolResult": {
                "type": "object",
                "description": "Result of one tool call.",
                "properties": {
                    "ok": {"type": "boolean", "description": "false when the tool reported an error."},
                    "result": {"description": "The tool's JSON result (or its error object)."},
                    "image": {"type": "string",
                              "description": "data: URL of a screenshot (only with _include_image=true)."},
                    "image_saved_to": {"type": "string",
                                       "description": "Where a screenshot was saved when not inlined."},
                    "image_note": {"type": "string"}},
                "required": ["ok"]},
            "Error": {"type": "object", "properties": {"ok": {"type": "boolean", "const": False},
                                                       "error": {"type": "string"}},
                      "required": ["error"]},
            "Health": {"type": "object", "properties": {
                "app": {"type": "string"}, "ok": {"type": "boolean"}, "pid": {"type": "integer"},
                "paused": {"type": "boolean"}}},
        },
        "responses": {
            "Unauthorized": {"summary": "Missing or wrong token",
                             "description": "The Bearer token is missing or wrong.",
                             "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Error"}}}},
            "BadRequest": {"summary": "Body is not a JSON object",
                           "description": "The request body must be a JSON object of arguments.",
                           "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Error"}}}},
        },
    }


def openapi_spec(bridge, version=None):
    """OpenAPI description of every tool (POST /tools/<name>), for OpenAPI tool servers
    (Open WebUI and other Ollama / OpenAI-function-calling front-ends that don't speak MCP).
    Default OpenAPI 3.2.1 (nested tags, $self, server name, response summaries);
    version='3.1' returns the same API as an OpenAPI 3.1.0 document for older tools."""
    v32 = not (version and str(version).startswith("3.1"))
    port = bridge.port or S.DEFAULT_PORT
    base = "http://127.0.0.1:%d" % port
    paths = {}
    _offered = {x["name"] for x in S.public_tools()}          # follows the tool profile
    for t in [x for x in S.TOOLS if x["name"] in _offered]:
        schema = dict(t["inputSchema"])
        schema.setdefault("type", "object")
        schema = dict(schema)
        schema["properties"] = dict(schema.get("properties") or {})
        if t["name"] == "screenshot":
            schema["properties"]["_include_image"] = {
                "type": "boolean", "default": False,
                "description": "Return the screenshot as a data: URL (otherwise it is saved to a file)."}
        ok_resp = {"description": "Tool result (check ok).",
                   "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ToolResult"}}}}
        if v32:
            ok_resp = dict(summary="Tool result", **ok_resp)
        op = {
            "operationId": t["name"],
            "summary": t["description"].split(". ")[0][:120],
            "description": t["description"],
            "tags": [_TOOL_TAG.get(t["name"], "Controls")],
            "requestBody": {"required": False,
                            "content": {"application/json": {"schema": schema}}},
            "responses": {"200": ok_resp,
                          "400": {"$ref": "#/components/responses/BadRequest"},
                          "401": {"$ref": "#/components/responses/Unauthorized"}},
        }
        if t.get("readOnly"):
            op["x-read-only"] = True
        paths["/tools/" + t["name"]] = {"post": op}
    health_ok = {"description": "The app is running and AI control is on.",
                 "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Health"}}}}
    if v32:
        health_ok = dict(summary="Running", **health_ok)
    paths["/health"] = {"get": {"operationId": "health", "summary": "Is the app running?",
                                "tags": ["Look"],
                                "responses": {"200": health_ok,
                                              "401": {"$ref": "#/components/responses/Unauthorized"}}}}
    tags = []
    for name, parent, summary in _TAG_TREE:
        if v32:
            tg = {"name": name, "summary": name, "description": summary, "kind": "nav"}
            if parent:
                tg["parent"] = parent
        else:
            tg = {"name": name, "description": summary}
        tags.append(tg)
    if not v32:                                   # 3.1 has no nesting: list only the leaf tags
        used = set(_TOOL_TAG.values()) | {"Look"}
        tags = [tg for tg in tags if tg["name"] in used]
    server = {"url": base, "description": "Gel Blot Analyzer on this computer"}
    if v32:
        server["name"] = S.SERVER_NAME
    doc = {"openapi": OPENAPI_VERSION if v32 else OPENAPI_LEGACY_VERSION}
    if v32:
        doc["$self"] = base + "/openapi.json"
    doc.update({
        "info": {"title": S.SERVER_TITLE + " tools", "version": S.SERVER_VERSION,
                 "summary": "Operate Gel Blot Analyzer: gel/blot analysis, densitometry, figures.",
                 "description": S.instructions(),
                 "license": {"name": "Proprietary", "identifier": "LicenseRef-Proprietary"}},
        "servers": [server],
        "tags": tags,
        "paths": paths,
        "components": _openapi_components(),
        "security": [{"bearer": []}],
    })
    if not v32:                                   # Response.summary is new in 3.2
        for r in doc["components"]["responses"].values():
            r.pop("summary", None)
    return doc


def _openapi_result(content, is_err, include_image):
    out = {"ok": not is_err}
    for c in content:
        if c["type"] == "text":
            try:
                out["result"] = json.loads(c["text"])
            except ValueError:
                out["result"] = c["text"]
        elif c["type"] == "image":
            if include_image:
                out["image"] = "data:%s;base64,%s" % (c["mimeType"], c["data"])
            else:
                # Text-only models: a base64 image would flood the context window. Keep a
                # copy on disk and say where it is instead.
                try:
                    d = os.path.join(S.state_dir(), "screenshots")
                    os.makedirs(d, exist_ok=True)
                    p = os.path.join(d, "shot_%d.png" % int(time.time() * 1000))
                    with open(p, "wb") as f:
                        f.write(base64.b64decode(c["data"]))
                    out["image_saved_to"] = p
                except Exception:
                    pass
                out["image_note"] = ("Image omitted for text-only tool calling; send "
                                     "\"_include_image\": true to receive it as a data URL.")
    return out


def _make_handler(bridge):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GelBlotAnalyzerMCP/1.0"
        protocol_version = "HTTP/1.1"

        def log_message(self, *_a):      # keep the console quiet
            pass

        def _cors(self):
            origin = self.headers.get("Origin")
            if origin and _LOCAL_ORIGIN.match(origin):
                return {"Access-Control-Allow-Origin": origin, "Vary": "Origin",
                        "Access-Control-Allow-Headers": "Authorization, Content-Type, X-GBA-Token, "
                                                        "Mcp-Session-Id, Mcp-Protocol-Version",
                        "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
                        "Access-Control-Expose-Headers": "Mcp-Session-Id"}
            return {}

        def _send(self, code, body=None, ctype="application/json", extra=None):
            data = b"" if body is None else (body if isinstance(body, bytes) else
                                              json.dumps(S.json_safe(_jsonable(body)),
                                                         allow_nan=False).encode("utf-8"))
            self.send_response(code)
            if data:
                self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            hdrs = dict(self._cors())
            hdrs.update(extra or {})
            for k, v in hdrs.items():
                self.send_header(k, v)
            self.end_headers()
            if data:
                self.wfile.write(data)

        def _origin_ok(self):
            origin = self.headers.get("Origin")
            return not origin or bool(_LOCAL_ORIGIN.match(origin))

        def _authorized(self):
            if not self._origin_ok():
                return False
            tok = bridge.settings.get("token", "")
            auth = self.headers.get("Authorization", "")
            given = ""
            if auth.lower().startswith("bearer "):
                given = auth[7:].strip()
            given = given or self.headers.get("X-GBA-Token", "")
            if not given:
                q = parse_qs(urlparse(self.path).query)
                given = (q.get("token") or [""])[0]
            return bool(tok) and secrets.compare_digest(given, tok)

        def _read_json(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n).decode("utf-8-sig") if n else ""
            return json.loads(raw) if raw.strip() else None

        def do_OPTIONS(self):            # CORS preflight (browser-based tool servers)
            if not self._origin_ok():
                return self._send(403)
            return self._send(204)

        def do_GET(self):
            p = urlparse(self.path).path
            if p == "/health":
                if not self._authorized():
                    return self._send(401, {"error": "unauthorized"})
                return self._send(200, {"app": S.SERVER_TITLE, "ok": True, "pid": os.getpid(),
                                        "paused": bridge.paused})
            if p in ("/openapi.json", "/openapi-3.1.json", "/openapi-3.2.json"):
                if not self._origin_ok():
                    return self._send(403, {"error": "forbidden origin"})
                ver = (parse_qs(urlparse(self.path).query).get("version") or [""])[0]
                if p == "/openapi-3.1.json":
                    ver = "3.1"
                return self._send(200, openapi_spec(bridge, ver or None))
            if p == "/mcp":
                return self._send(405, {"error": "SSE stream not offered; POST JSON-RPC to /mcp."},
                                  extra={"Allow": "POST"})
            return self._send(404, {"error": "not found"})

        def do_DELETE(self):
            return self._send(200 if self._authorized() else 401)

        def do_POST(self):
            try:
                return self._do_post()
            except (BrokenPipeError, ConnectionResetError):
                return None                      # the client went away; nothing to answer
            except Exception as e:  # noqa: BLE001 - a dropped connection looks like a crash
                try:
                    return self._send(500, {"jsonrpc": "2.0", "id": None,
                                            "error": {"code": -32603,
                                                      "message": "Internal error: %s: %s"
                                                                 % (type(e).__name__, e)}})
                except Exception:
                    return None

        def _do_post(self):
            path = urlparse(self.path).path
            if path.startswith("/tools/"):
                return self._post_tool(path[len("/tools/"):])
            if path != "/mcp":
                return self._send(404, {"error": "not found"})
            if not self._authorized():
                return self._send(401, {"jsonrpc": "2.0", "id": None,
                                        "error": {"code": -32001, "message": "Missing or wrong token. "
                                                  "Copy the connection details from Settings > "
                                                  "AI Assistant Control."}})
            try:
                msg = self._read_json()
            except Exception:
                return self._send(400, {"jsonrpc": "2.0", "id": None,
                                        "error": {"code": -32700, "message": "Parse error"}})
            ua = self.headers.get("User-Agent", "")
            if ua:
                bridge.last_client = ua[:80]
            if isinstance(msg, list):
                out = [r for r in (_safe_rpc(bridge, m) for m in msg) if r is not None]
                return self._send(200, out) if out else self._send(202)
            resp = _safe_rpc(bridge, msg)
            if resp is None:
                return self._send(202)
            return self._send(200, resp, extra={"Mcp-Session-Id": "gba-%d" % os.getpid()})

        def _post_tool(self, name):
            """OpenAPI-style call: POST /tools/<name> with the arguments as the JSON body."""
            if not self._authorized():
                return self._send(401, {"ok": False, "error": "Missing or wrong token (Bearer)."})
            try:
                args = self._read_json() or {}
                if not isinstance(args, dict):
                    raise ValueError
            except Exception:
                return self._send(400, {"ok": False, "error": "Body must be a JSON object."})
            include_image = bool(args.pop("_include_image", False))
            if not bridge.last_client:
                bridge.last_client = "OpenAPI client"
            try:
                content, is_err = bridge.call_tool(name, args)
            except Exception as e:  # noqa: BLE001
                content, is_err = [_text({"error": "Internal error: %s: %s" % (type(e).__name__, e)})], True
            return self._send(200, _openapi_result(content, is_err, include_image))
    return Handler


def _safe_rpc(bridge, msg):
    """handle_rpc that turns any unexpected failure into a JSON-RPC error with the right id."""
    try:
        return handle_rpc(bridge, msg)
    except Exception as e:  # noqa: BLE001
        mid = msg.get("id") if isinstance(msg, dict) else None
        if isinstance(msg, dict) and mid is None:
            return None
        return {"jsonrpc": "2.0", "id": mid,
                "error": {"code": -32603, "message": "Internal error: %s: %s" % (type(e).__name__, e)}}


def handle_rpc(bridge, msg):
    """Shared MCP JSON-RPC handler (used by the HTTP endpoint)."""
    if not isinstance(msg, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}}
    mid = msg.get("id")
    method = msg.get("method")
    params = msg.get("params")
    if not isinstance(params, dict):
        params = {}
    if mid is None:                       # notification
        return None
    if not isinstance(method, str):
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32600, "message": "Invalid request: no method"}}

    def ok(result):
        return {"jsonrpc": "2.0", "id": mid, "result": result}
    if method == "initialize":
        pv = params.get("protocolVersion")
        info = params.get("clientInfo") or {}
        if info.get("name"):
            bridge.last_client = "%s %s" % (info.get("name"), info.get("version", ""))
            bridge.dispatcher.log.emit("info", "Client connected: %s" % bridge.last_client)
        return ok({"protocolVersion": pv if pv in S.SUPPORTED_PROTOCOL_VERSIONS else S.LATEST_PROTOCOL_VERSION,
                   "capabilities": {"tools": {"listChanged": False}},
                   "serverInfo": {"name": S.SERVER_NAME, "title": S.SERVER_TITLE,
                                  "version": S.SERVER_VERSION},
                   "instructions": S.instructions()})
    if method == "ping":
        return ok({})
    if method == "logging/setLevel":
        return ok({})
    if method == "tools/list":
        return ok({"tools": S.public_tools()})
    if method == "tools/call":
        if not params.get("name"):
            return {"jsonrpc": "2.0", "id": mid,
                    "error": {"code": -32602, "message": "tools/call needs params.name"}}
        try:
            content, is_err = bridge.call_tool(params.get("name"), params.get("arguments"))
        except Exception as e:  # noqa: BLE001 - never drop the request
            content, is_err = [_text({"error": "Internal error: %s: %s" % (type(e).__name__, e)})], True
        return ok({"content": content, "isError": bool(is_err)})
    if method in ("resources/list",):
        return ok({"resources": []})
    if method in ("prompts/list",):
        return ok({"prompts": []})
    if method == "resources/templates/list":
        return ok({"resourceTemplates": []})
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "Method not found: %s" % method}}


# =============================================================================================
# Connecting AI apps (plug and play)
# =============================================================================================
def _is_msix():
    """True when running from a Microsoft Store / MSIX package (installed under the protected,
    versioned WindowsApps folder that other programs can't launch by path)."""
    return sys.platform == "win32" and "\\windowsapps\\" in os.path.abspath(sys.executable).lower()


def stdio_launch_spec():
    """(command, args) an AI app should run to reach this installation over stdio MCP."""
    if getattr(sys, "frozen", False):
        if _is_msix():
            alias = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WindowsApps",
                                 S.APP_ALIAS + ".exe")
            return (alias if os.path.exists(alias) else S.APP_ALIAS), ["--mcp-stdio"]
        return sys.executable, ["--mcp-stdio"]
    here = os.path.dirname(os.path.abspath(__file__))
    return sys.executable, [os.path.join(here, "gba_mcp_server.py")]


def _client_targets():
    """Known AI apps with a JSON `mcpServers` config: (name, config path, detected?)."""
    home = os.path.expanduser("~")
    out = []
    if sys.platform == "darwin":
        claude = os.path.join(home, "Library", "Application Support", "Claude",
                              "claude_desktop_config.json")
    elif sys.platform == "win32":
        claude = os.path.join(os.environ.get("APPDATA", ""), "Claude", "claude_desktop_config.json")
        # Claude Desktop installed from an MSIX package keeps its config in its own container
        import glob
        pk = glob.glob(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Packages", "Claude_*",
                                    "LocalCache", "Roaming", "Claude"))
        if pk and not os.path.isdir(os.path.dirname(claude)):
            claude = os.path.join(pk[0], "claude_desktop_config.json")
    else:
        claude = os.path.join(home, ".config", "Claude", "claude_desktop_config.json")
    out.append(("Claude Desktop", claude, os.path.isdir(os.path.dirname(claude))))
    lm = os.path.join(home, ".lmstudio", "mcp.json")
    out.append(("LM Studio", lm, os.path.isdir(os.path.dirname(lm))))
    cur = os.path.join(home, ".cursor", "mcp.json")
    out.append(("Cursor", cur, os.path.isdir(os.path.dirname(cur))))
    return out


def server_entry():
    cmd, args = stdio_launch_spec()
    return {"command": cmd, "args": args}


def install_client_config(path):
    """Add/refresh our entry in a client's mcpServers JSON. Keeps everything else, writes a
    one-time backup, and never overwrites a file it can't parse. Returns a message."""
    data = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                txt = f.read()
            data = json.loads(txt) if txt.strip() else {}
        except Exception as e:
            raise ToolError("%s is not valid JSON (%s). It was left untouched — fix it or add the "
                            "entry manually." % (path, e))
        if not isinstance(data, dict):
            raise ToolError("%s has an unexpected format; left untouched." % path)
        bak = path + ".bak-gel-blot-analyzer"
        if not os.path.exists(bak):
            try:
                with open(bak, "w", encoding="utf-8") as f:
                    f.write(txt)
            except Exception:
                pass
    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
    servers[S.SERVER_NAME] = server_entry()
    data["mcpServers"] = servers
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp-gba"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)
    return path


def _quote(s):
    return '"%s"' % s if (" " in s or "\\" in s) else s


def claude_code_command():
    cmd, args = stdio_launch_spec()
    return "claude mcp add %s -- %s" % (S.SERVER_NAME, " ".join(_quote(x) for x in [cmd] + args))


def other_clients_text(bridge):
    port = bridge.port or int(bridge.settings.get("port") or S.DEFAULT_PORT)
    tok = bridge.settings.get("token", "")
    return (
        "GEL BLOT ANALYZER — AI CONNECTION DETAILS\n"
        "(AI Assistant Control must be ON in Settings.)\n\n"
        "1) Apps that launch an MCP server (LM Studio, Claude Desktop, Cursor, mcphost, ollmcp,\n"
        "   Continue, Cline, ...) — add this to the app's mcpServers config:\n\n"
        + json.dumps({"mcpServers": {S.SERVER_NAME: server_entry()}}, indent=2) +
        "\n\n2) Apps that connect to an MCP URL (Claude Code, VS Code, LM Studio, ...):\n"
        "   URL:    http://127.0.0.1:%d/mcp\n"
        "   Header: Authorization: Bearer %s\n\n"
        "3) Ollama with Open WebUI (or any OpenAPI tool-server client):\n"
        "   Settings > Tools > Add tool server\n"
        "   URL:    http://127.0.0.1:%d          (spec: /openapi.json = OpenAPI 3.2.1; /openapi-3.1.json for 3.1 tools)\n"
        "   Auth:   Bearer  %s\n"
        "   Use a model that supports tool calling (e.g. Qwen 3, Llama 3.1+, Mistral Small).\n"
        % (port, tok, port, tok))


# =============================================================================================
# Settings tab group + activity window
# =============================================================================================
SETTINGS_GROUP_OBJECT_NAME = "GBA_AISettingsGroup"


class AIActivityWindow(QDialog):
    """Live log of what the AI is doing, with Pause. Single reused instance (never re-created,
    so it can't leak). Its controls are never reachable by the AI."""

    def __init__(self, bridge):
        super().__init__(bridge.win)
        self.bridge = bridge
        self.setObjectName(PANEL_OBJECT_NAME)
        self.setWindowTitle("AI Activity")
        self.setModal(False)
        self.setWindowFlag(Qt.Tool, True)
        self.resize(560, 420)
        lay = QVBoxLayout(self)
        self.state_lbl = QLabel()
        self.state_lbl.setWordWrap(True)
        self.state_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.state_lbl)
        self.pause_cb = QCheckBox("Pause the AI (its requests are refused until unticked)")
        self.pause_cb.setChecked(bridge.paused)
        self.pause_cb.toggled.connect(bridge.set_paused)
        lay.addWidget(self.pause_cb)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(800)
        f2 = QFont("Menlo" if sys.platform == "darwin" else "Consolas")
        f2.setStyleHint(QFont.Monospace)
        self.log.setFont(f2)
        lay.addWidget(self.log, 1)
        for level, line in bridge._log_lines:
            self.append_log(level, line)
        row = QHBoxLayout()
        sb = QPushButton("AI Settings…")
        sb.clicked.connect(bridge.show_settings)
        row.addWidget(sb)
        row.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.hide)
        row.addWidget(bb)
        lay.addLayout(row)
        self.refresh()

    def refresh(self):
        self.state_lbl.setText(self.bridge.state_html())
        self.pause_cb.blockSignals(True)
        self.pause_cb.setChecked(self.bridge.paused)
        self.pause_cb.blockSignals(False)

    def append_log(self, level, line):
        color = {"error": "#DC2626", "warn": "#B45309", "ok": "#15803D",
                 "call": "#7C3AED"}.get(level, "")
        esc = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.log.appendHtml("<span style='color:%s'>%s</span>" % (color, esc) if color else esc)


def build_settings_group(bridge):
    """The 'AI Assistant Control (MCP)' group shown in the Settings tab. Changes apply
    immediately (like Autosave). OFF by default."""
    st = bridge.settings
    g = QGroupBox("AI Assistant Control (MCP)")
    g.setObjectName(SETTINGS_GROUP_OBJECT_NAME)
    lay = QVBoxLayout(g)
    lay.setSpacing(8)

    w = {}
    w["enable"] = QCheckBox("Allow AI assistants to control Gel Blot Analyzer")
    w["enable"].setChecked(bool(st.get("enabled")))
    w["enable"].setToolTip(
        "Starts a private local server (this computer only, token-protected) that lets AI apps —\n"
        "Claude, LM Studio, Ollama front-ends, Cursor, VS Code... — operate the program through\n"
        "the Model Context Protocol. Everything the AI does is shown live. Off by default.")
    lay.addWidget(w["enable"])
    w["status"] = QLabel()
    w["status"].setWordWrap(True)
    w["status"].setTextInteractionFlags(Qt.TextSelectableByMouse)
    lay.addWidget(w["status"])

    form = QFormLayout()
    w["perm"] = QComboBox()
    w["perm"].addItems(["Full control", "View only (screenshots and reading results)"])
    w["perm"].setCurrentIndex(1 if st.get("permission") == "view" else 0)
    form.addRow("Permission:", w["perm"])
    w["profile"] = QComboBox()
    w["profile"].addItems(["All tools (Claude, ChatGPT and other large models)",
                           "Essential tools (small local models: Ollama, LM Studio)"])
    w["profile"].setCurrentIndex(1 if st.get("tool_profile") == "essential" else 0)
    w["profile"].setToolTip(
        "Small local models get confused by a long tool list and may not even see all of it.\n"
        "'Essential' offers only the core tools (open, analyze, ladder, standards, export) with\n"
        "short instructions. Reconnect the AI app after changing this.")
    form.addRow("Tools offered:", w["profile"])
    w["delay"] = QSpinBox()
    w["delay"].setRange(0, 3000)
    w["delay"].setSingleStep(50)
    w["delay"].setSuffix(" ms")
    w["delay"].setValue(bridge.step_delay())
    w["delay"].setToolTip("Pause before each click or change so you can follow along. 0 = full speed.")
    form.addRow("Step delay:", w["delay"])
    lay.addLayout(form)
    w["overlays"] = QCheckBox("Show the AI cursor and control highlights (live preview)")
    w["overlays"].setChecked(bridge.overlays_on())
    lay.addWidget(w["overlays"])
    w["pause"] = QCheckBox("Pause the AI")
    w["pause"].setChecked(bridge.paused)
    lay.addWidget(w["pause"])

    lay.addWidget(QLabel("<b>Connect an AI app</b> (one click — then restart that app):"))
    row1 = QHBoxLayout()
    w["connect"] = {}
    for name, path, found in _client_targets():
        b = QPushButton(name)
        b.setToolTip(("Add Gel Blot Analyzer to %s's MCP settings:\n%s" % (name, path)) if found
                     else "%s was not found on this computer — the settings will be copied to "
                          "the clipboard instead." % name)
        b.clicked.connect(lambda _=False, n=name, p=path, f=found: bridge.connect_client(n, p, f))
        row1.addWidget(b)
        w["connect"][name] = b
    lay.addLayout(row1)
    row2 = QHBoxLayout()
    cc = QPushButton("Claude Code")
    cc.setToolTip("Copy the 'claude mcp add' command to the clipboard.")
    cc.clicked.connect(bridge.copy_claude_code)
    row2.addWidget(cc)
    other = QPushButton("Ollama / other apps…")
    other.setToolTip("Connection details for any other MCP app, and the OpenAPI tool-server URL "
                     "for Ollama + Open WebUI.")
    other.clicked.connect(bridge.show_other_clients)
    row2.addWidget(other)
    lay.addLayout(row2)
    row3 = QHBoxLayout()
    act = QPushButton("Activity Log…")
    act.clicked.connect(bridge.show_activity)
    row3.addWidget(act)
    tok = QPushButton("New Token")
    tok.setToolTip("Revoke access for every connected AI app at once (URL-based apps must be "
                   "reconnected; one-click connections keep working).")
    tok.clicked.connect(bridge.ask_regenerate_token)
    row3.addWidget(tok)
    row3.addStretch(1)
    lay.addLayout(row3)
    note = QLabel("The AI works in this window: a violet AI cursor shows its clicks and every "
                  "control it changes is outlined first. See MCP_SETUP_GUIDE for details.")
    note.setWordWrap(True)
    note.setStyleSheet("color: palette(mid);")
    lay.addWidget(note)

    w["enable"].toggled.connect(bridge.set_enabled)
    w["perm"].currentIndexChanged.connect(
        lambda i: bridge.set_setting("permission", "view" if i == 1 else "full"))
    w["delay"].valueChanged.connect(lambda v: bridge.set_setting("step_delay_ms", int(v)))
    w["profile"].currentIndexChanged.connect(
        lambda i: bridge.set_setting("tool_profile", "essential" if i == 1 else "full"))
    w["overlays"].toggled.connect(lambda v: bridge.set_setting("show_overlays", bool(v)))
    w["pause"].toggled.connect(bridge.set_paused)
    bridge.settings_widgets = w
    bridge.settings_group = g
    bridge._refresh_indicator()
    return g


# =============================================================================================
# Installation into the main window
# =============================================================================================
def install(win):
    """Create the bridge, put its group in the Settings tab, add the Tools menu entries and the
    status-bar indicator. The server starts only if the USER enabled AI control in Settings."""
    bridge = AIBridge(win)
    win.ai_bridge = bridge

    container = getattr(win, "ai_settings_container", None)
    if container is not None:
        try:
            container.addWidget(build_settings_group(bridge))
        except Exception:
            traceback.print_exc()

    act = QAction("AI Assistant Control (MCP)…", win)
    act.setToolTip("Let an AI assistant operate the app (Model Context Protocol), with live preview.")
    act.triggered.connect(bridge.show_settings)
    win.ai_control_action = act
    act2 = QAction("AI Activity Log…", win)
    act2.triggered.connect(bridge.show_activity)
    win.ai_activity_action = act2
    try:
        for top in win.menuBar().actions():
            if top.text().replace("&", "") == "Tools" and top.menu() is not None:
                top.menu().addSeparator()
                top.menu().addAction(act)
                top.menu().addAction(act2)
                break
    except Exception:
        pass

    lab = QLabel("")
    lab.setStyleSheet("color:#7C3AED; font-weight:600; padding:0 6px;")
    lab.setToolTip("AI assistant control — Tools > AI Activity Log… for details.")
    lab.setVisible(False)
    try:
        win.statusBar().addPermanentWidget(lab)
    except Exception:
        pass
    bridge._status_label = lab

    if bridge.settings.get("enabled"):
        bridge.start()
    app = QApplication.instance()
    if app is not None:
        app.aboutToQuit.connect(bridge.stop)
    return bridge


# =============================================================================================
# small helpers
# =============================================================================================
def _in_ai_settings(w):
    cur = w
    while cur is not None:
        if cur.objectName() == "GBA_AISettingsGroup":
            return True
        cur = cur.parentWidget()
    return False


def _check_user_only(w):
    if w is not None and w.property("gbaUserOnly"):
        raise ToolError("This confirmation is reserved for the user — wait for them to answer it.")


def _text(obj):
    # _jsonable first: default=str alone turned numpy arrays into truncated "[1 2 ... 9]"
    # strings and numpy dict keys into a TypeError.
    return {"type": "text", "text": json.dumps(S.json_safe(_jsonable(obj)), indent=1,
                                                ensure_ascii=False, default=str)}


def _plain(s):
    s = re.sub(r"<br\s*/?>", "\n", str(s or ""), flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return s.strip()


def _btn_text(b):
    return (b.text() or b.toolTip().split("\n")[0] or b.accessibleName() or "").replace("&", "").strip()


def _norm(s):
    return re.sub(r"[^a-z0-9]+", "", str(s or "").replace("&", "").lower())


def _act_name(act):
    return re.sub(r"\s*[▶…]+\s*$", "", (act.text() or "").replace("&", "")).replace("...", "").strip()


def _r4(v):
    try:
        return None if v is None else round(float(v), 4)
    except (TypeError, ValueError):
        return v


def _r(v):
    try:
        return round(float(v), 2)
    except Exception:
        return v


def _jsonable(v):
    try:
        json.dumps(v)
        return v
    except TypeError:
        if isinstance(v, dict):
            return {str(k): _jsonable(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [_jsonable(x) for x in v]
        if isinstance(v, (set, frozenset)):
            return [_jsonable(x) for x in sorted(v, key=repr)]
        if hasattr(v, "tolist"):
            try:
                return _jsonable(v.tolist())
            except Exception:
                pass
        if isinstance(v, QColor):
            return v.name()
        try:
            return float(v)
        except Exception:
            return str(v)


def _safe_text(w):
    try:
        return w.text() if w is not None else None
    except Exception:
        return None


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, (int, float, str, bool)):
        return v
    return str(v)


def _alive(bridge, cid):
    try:
        bridge.gui(lambda: bridge._resolve_control(cid) and True, timeout=3)
        return True
    except ToolError:
        return False


def _app_global(win, name, default=None):
    try:
        return win.update_live_view.__globals__.get(name, default)
    except Exception:
        return default


def _fmt_name(img):
    try:
        return img.format().name
    except Exception:
        return str(img.format())


def _bit_depth(img):
    f = img.format()
    if f in (QImage.Format_Grayscale16, QImage.Format_RGBA64, QImage.Format_RGBX64,
             QImage.Format_RGBA64_Premultiplied):
        return 16
    return 8


def _fit(img, max_size):
    if max(img.width(), img.height()) <= max_size:
        return img.convertToFormat(QImage.Format_ARGB32) if img.format() != QImage.Format_ARGB32 else img
    return img.scaled(max_size, max_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def _png(img):
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.WriteOnly)
    img.save(buf, "PNG")
    buf.close()
    return bytes(ba.data())


def _draw_grid(img, k, iw, ih, step=None):
    """Coordinate grid in IMAGE px over a (scaled) render; labels on the top/left edges."""
    out = QImage(img.size(), QImage.Format_ARGB32)
    out.fill(Qt.white)
    p = QPainter(out)
    p.drawImage(0, 0, img)
    if not step:
        target = max(iw, ih) / 10.0
        for s in (10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000):
            step = s
            if s >= target:
                break
    step = max(1, int(step))
    f = QFont()
    f.setPixelSize(max(9, min(14, int(out.width() / 70))))
    f.setBold(True)
    p.setFont(f)
    fm = QFontMetrics(f)
    pen = QPen(QColor(255, 0, 170, 150), 1)
    for axis in ("x", "y"):
        lim = iw if axis == "x" else ih
        v = 0
        while v <= lim:
            pos = v * k
            p.setPen(pen)
            if axis == "x":
                p.drawLine(QPointF(pos, 0), QPointF(pos, out.height()))
            else:
                p.drawLine(QPointF(0, pos), QPointF(out.width(), pos))
            if v > 0:
                t = str(v)
                w = fm.horizontalAdvance(t) + 4
                h = fm.height()
                r = QRectF(pos + 2, 1, w, h) if axis == "x" else QRectF(1, pos + 1, w, h)
                p.fillRect(r, QColor(255, 255, 255, 215))
                p.setPen(QColor(190, 0, 120))
                p.drawText(r, Qt.AlignCenter, t)
            v += step
    p.end()
    return out


def _kind(w):
    if isinstance(w, QRadioButton):
        return "radio"
    if isinstance(w, QCheckBox):
        return "checkbox"
    if isinstance(w, QAbstractButton):
        return "toggle_button" if w.isCheckable() else "button"
    if isinstance(w, QAbstractSlider):
        return "slider"
    if isinstance(w, QDoubleSpinBox):
        return "number"
    if isinstance(w, QSpinBox):
        return "integer"
    if isinstance(w, QAbstractSpinBox):
        return "spinbox"
    if isinstance(w, QComboBox):
        return "combo"
    if isinstance(w, QLineEdit):
        return "text"
    if isinstance(w, (QTextEdit, QPlainTextEdit)):
        return "multiline_text"
    if isinstance(w, QTabWidget):
        return "tabs"
    if isinstance(w, QListWidget):
        return "list"
    if isinstance(w, QTableView):
        return "table"
    if isinstance(w, QGroupBox):
        return "checkable_group"
    if isinstance(w, QLabel):
        return "label"
    return type(w).__name__


def _value_of(w):
    d = {}
    try:
        if isinstance(w, QAbstractButton):
            if w.isCheckable():
                d["checked"] = w.isChecked()
        elif isinstance(w, QAbstractSlider):
            d.update(value=w.value(), min=w.minimum(), max=w.maximum())
        elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
            d.update(value=w.value(), min=w.minimum(), max=w.maximum())
            if w.suffix():
                d["suffix"] = w.suffix().strip()
        elif isinstance(w, QAbstractSpinBox):
            d["value"] = w.text()
        elif isinstance(w, QComboBox):
            items = [w.itemText(i) for i in range(w.count())]
            d.update(value=w.currentText(), options=items[:60])
            if len(items) > 60:
                d["options_truncated"] = len(items)
            if w.isEditable():
                d["editable"] = True
        elif isinstance(w, QLineEdit):
            d["value"] = w.text()
            if w.placeholderText():
                d["placeholder"] = w.placeholderText()
            if w.isReadOnly():
                d["read_only"] = True
        elif isinstance(w, (QTextEdit, QPlainTextEdit)):
            t = w.toPlainText()
            d["value"] = t[:800] + ("…" if len(t) > 800 else "")
            if w.isReadOnly():
                d["read_only"] = True
        elif isinstance(w, QTabWidget):
            d.update(value=w.tabText(w.currentIndex()).replace("&", ""),
                     options=[w.tabText(i).replace("&", "") for i in range(w.count())])
        elif isinstance(w, QListWidget):
            items = [w.item(i).text() for i in range(min(w.count(), 60))]
            cur = w.currentItem()
            d.update(value=cur.text() if cur is not None else None, options=items)
        elif isinstance(w, QTableView):
            m = w.model()
            if m is not None:
                d.update(rows=m.rowCount(), columns=m.columnCount(),
                         note="use read_table")
        elif isinstance(w, QGroupBox):
            d["checked"] = w.isChecked()
        elif isinstance(w, QLabel):
            d["text"] = _plain(w.text())[:400]
    except RuntimeError:
        pass
    return d


def _to_bool(v):
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on", "checked")
    return bool(v)


def _set_value(w, value):
    if isinstance(w, QAbstractButton):
        if w.isCheckable():
            want = _to_bool(value)
            if isinstance(w, QRadioButton):
                if want and not w.isChecked():
                    w.click()
            elif w.isChecked() != want:
                w.click()
            return {"checked": w.isChecked()}
        w.click()
        return {"clicked": True}
    if isinstance(w, QGroupBox):
        w.setChecked(_to_bool(value))
        return {"checked": w.isChecked()}
    if isinstance(w, QAbstractSlider):
        v = int(round(float(value)))
        if v < w.minimum() or v > w.maximum():
            raise ToolError("Value %s outside %d..%d" % (value, w.minimum(), w.maximum()))
        w.setSliderDown(True)
        w.setValue(v)
        w.setSliderDown(False)          # emits sliderReleased like a real drag
        return {"value": w.value()}
    if isinstance(w, (QSpinBox, QDoubleSpinBox)):
        v = float(value)
        if v < w.minimum() - 1e-9 or v > w.maximum() + 1e-9:
            raise ToolError("Value %s outside %s..%s" % (value, w.minimum(), w.maximum()))
        w.setValue(int(round(v)) if isinstance(w, QSpinBox) else v)
        w.editingFinished.emit()
        return {"value": w.value()}
    if isinstance(w, QComboBox):
        idx = -1
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            idx = int(value)
        else:
            s = str(value)
            idx = w.findText(s, Qt.MatchFixedString)
            if idx < 0:
                for i in range(w.count()):
                    if s.lower() in w.itemText(i).lower():
                        idx = i
                        break
        if idx < 0 or idx >= w.count():
            if w.isEditable():
                w.setEditText(str(value))
                return {"value": w.currentText()}
            raise ToolError("'%s' is not an option. Options: %s"
                            % (value, [w.itemText(i) for i in range(w.count())][:40]))
        w.setCurrentIndex(idx)
        w.activated.emit(idx)
        w.textActivated.emit(w.itemText(idx))
        return {"value": w.currentText()}
    if isinstance(w, QLineEdit):
        if w.isReadOnly():
            raise ToolError("This field is read-only.")
        w.setText(str(value))
        w.textEdited.emit(w.text())
        w.editingFinished.emit()
        return {"value": w.text()}
    if isinstance(w, (QTextEdit, QPlainTextEdit)):
        if w.isReadOnly():
            raise ToolError("This field is read-only.")
        w.setPlainText(str(value))
        return {"value": w.toPlainText()[:200]}
    if isinstance(w, QTabWidget):
        s = str(value).lower()
        for i in range(w.count()):
            if s in w.tabText(i).replace("&", "").lower():
                w.setCurrentIndex(i)
                return {"value": w.tabText(i)}
        raise ToolError("No tab '%s'." % value)
    if isinstance(w, QListWidget):
        s = str(value).lower()
        for i in range(w.count()):
            if w.item(i).text().lower() == s or s in w.item(i).text().lower():
                w.setCurrentRow(i)
                w.itemClicked.emit(w.item(i))
                return {"value": w.item(i).text()}
        raise ToolError("No item '%s'." % value)
    raise ToolError("Controls of kind '%s' cannot be set." % _kind(w))


def _clean_smart_args(a):
    """Small local models often send numbers as strings and fill every optional field with
    placeholder values. Coerce what is meaningful, drop what is clearly not."""
    a = dict(a or {})

    def num(k, lo, hi, as_int=False):
        v = a.get(k)
        if v is None or v == "":
            a.pop(k, None)
            return
        try:
            v = float(v)
        except (TypeError, ValueError):
            a.pop(k, None)
            return
        if not (lo <= v <= hi):
            a.pop(k, None)               # out of range = placeholder, use the default
            return
        a[k] = int(round(v)) if as_int else v
    num("expected_lanes", 2, 60, True)
    num("lane", 1, 60, True)
    num("min_snr", 2, 100)
    num("min_relative_intensity", 0.0005, 0.5)
    num("gap", 0, 5000, True)
    num("scale_percent", 10, 300)
    for k in ("x0", "x1", "y0", "y1"):
        num(k, -1e6, 1e6)
    for k in ("ladder_lanes",):
        v = a.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            v = [v]
        if isinstance(v, str):
            v = re.findall(r"\d+", v)          # "[8, 1]", "1 and 8", "1,8" ...
        if isinstance(v, list):
            out = []
            for x in v:
                try:
                    out.append(int(float(x)))
                except (TypeError, ValueError):
                    pass
            a[k] = out
        elif v is not None:
            a.pop(k, None)
    for k in ("densitometry", "padding", "review", "fix_polarity", "label_lanes", "fit",
              "rasterize", "remove_noise_bands", "replace"):
        v = a.get(k)
        if isinstance(v, str):
            a[k] = v.strip().lower() in ("1", "true", "yes", "on")
    st = a.get("standards")
    if isinstance(st, str):                  # "[{lane: 2, quantity: 250}, ...]" written as text
        try:
            st = json.loads(st)
        except ValueError:
            st = [{"lane": int(l), "quantity": float(q)} for l, q in
                  re.findall(r"lane\W*(\d+)\W+(?:quantity|qty|amount)\W*([0-9.]+)", st, re.I)]
        a["standards"] = st
    if isinstance(a.get("standards"), dict):     # {"2": 250, "3": 500}
        a["standards"] = [{"lane": k, "quantity": v} for k, v in a["standards"].items()]
    for k in ("preset", "region", "lanes", "lane_labels"):
        if a.get(k) in ("", None, [], {}, "none", "None", "null"):
            a.pop(k, None)
    r = a.get("region")
    if r is not None and not (isinstance(r, dict) and all(k in r for k in ("x", "y", "width", "height"))):
        a.pop("region", None)
    return a


_SMART_TOOLS = {"inspect_gel", "fix_band_polarity", "label_mw_ladder", "auto_analyze_gel",
                "quantify_with_standards", "combine_images", "get_workflow_guide"}


def _summarize_args(args):
    parts = []
    for k, v in (args or {}).items():
        s = json.dumps(_jsonable(v), ensure_ascii=False, default=str)
        if len(s) > 40:
            s = s[:37] + "…"
        parts.append("%s=%s" % (k, s))
    return ", ".join(parts)
