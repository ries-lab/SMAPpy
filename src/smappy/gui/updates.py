"""*Help > Check for updates...*, and the daily check that runs on its own.

The request is QtNetwork's, on the GUI thread: asynchronous without a thread
of our own (`collector`'s reasons to keep Python threads away from Qt
objects), and with the system's certificates and proxy, which a python.org
Python on a Mac does not have for ``urllib``.  A check that fails says so
when asked for and says nothing when it ran on its own -- offline is not an
error worth a dialog.

What it finds is offered, never installed unasked: the dialog gives the
command for this installation (`smappy.updates.update_command`) and copies
it, and where the install is pip, uv, pixi or a checkout, *Update and restart* hands it to
`smappy.updater`, which installs once SMAPpy has closed and starts it again;
the next start says how that went (`Updates.report_last_update`).

A checkout is asked of git instead of PyPI (`CheckoutChecker`): new commits
on its branch, or its files changed under the running SMAPpy -- which is
what a landing does -- offered the same way.
"""
from __future__ import annotations

import sys
from typing import List, Optional

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton, QWidget

from .. import updater, updates

START_DELAY_MS = 5000           # after the windows are up and a file has started loading
TIMEOUT_MS = 10000


def note(what: str, **fields) -> None:
    """An ``update`` event of the usage log (`smappy.usage_log`, nothing
    while it is off): a check and what it found, an offer shown and opened,
    *Update and restart* pressed and how it ended.  A copy nine releases
    behind (a usage log of 2026-12) could not tell an update never offered
    from one offered and kept waiting, or one that failed."""
    try:
        from .. import usage_log
        usage_log.event("update", what=what, installed=updates.installed(), **fields)
    except Exception as error:          # noqa: BLE001 -- a log must not cost an update
        print(f"usage log: {error}")


class UpdateChecker(QObject):
    """One request to PyPI at a time; `answered` gets the newest release, or
    None and what went wrong."""

    answered = Signal(object, str)

    def __init__(self, parent: Optional[QObject] = None, url: str = updates.PYPI_JSON):
        super().__init__(parent)
        self.url = url
        self._manager = None
        self._reply = None

    def check(self) -> None:
        if self._reply is not None:
            return
        from PySide6.QtNetwork import (QNetworkAccessManager, QNetworkProxyFactory,
                                       QNetworkRequest)
        if self._manager is None:
            QNetworkProxyFactory.setUseSystemConfiguration(True)
            self._manager = QNetworkAccessManager(self)
        request = QNetworkRequest(QUrl(self.url))
        request.setTransferTimeout(TIMEOUT_MS)
        request.setRawHeader(b"User-Agent", f"SMAPpy/{updates.installed()}".encode())
        request.setRawHeader(b"Accept", b"application/json")
        self._reply = self._manager.get(request)
        self._reply.finished.connect(self._finished)

    def _finished(self) -> None:
        from PySide6.QtNetwork import QNetworkReply
        reply, self._reply = self._reply, None
        try:
            if reply.error() != QNetworkReply.NetworkError.NoError:
                self.answered.emit(None, reply.errorString())
                return
            newest = updates.newest_from(bytes(reply.readAll()))
            if newest is None:
                self.answered.emit(None, "PyPI's answer named no version")
                return
            try:
                updates.remember(newest)
            except OSError:
                pass                    # a read-only config costs the memory, not the answer
            self.answered.emit(newest, "")
        except Exception as error:      # a slot of a Qt signal must not raise
            print(f"update check: {error}")
        finally:
            reply.deleteLater()


def install_commands() -> Optional[List[List[str]]]:
    """What *Update and restart* would run here, or None where it is not offered."""
    kind = updates.how_installed()
    installer = ""
    if kind == "checkout":
        dist = updates._distribution()
        installer = updates._installer(dist) if dist is not None else ""
    return updater.commands(kind, sys.executable,
                            workspace=updates.pixi_environment(), pip=updates.has_pip(),
                            version=updates.known_newer(),
                            source=updates.checkout_source() if kind == "checkout" else None,
                            installer=installer)


class CheckoutChecker(QObject):
    """A checkout's check: ``git fetch``, then how many commits its upstream
    has that it lacks.  QProcess, so the GUI thread never waits on the
    network and no Python thread is involved; `answered` gets the count, or
    None and what git said."""

    answered = Signal(object, str)

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._process = None

    def check(self) -> None:
        if self._process is not None:
            return
        git, source = updater.find_git(), updates.checkout_source()
        if not (git and source):
            self.answered.emit(None, "no git, or no checkout folder")
            return
        self._git, self._source = git, str(source)
        self._run(["fetch", "--quiet"], self._fetched)

    def _run(self, args, then) -> None:
        from PySide6.QtCore import QProcess, QProcessEnvironment
        process = QProcess(self)
        env = QProcessEnvironment()
        for key, value in updates.git_env().items():
            env.insert(key, value)
        process.setProcessEnvironment(env)
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.finished.connect(lambda *_, p=process: self._done(p, then))
        process.errorOccurred.connect(lambda *_, p=process: self._done(p, then))
        self._process = process
        # a fetch that hangs is killed, and said; a timer object, whose signal
        # cannot leave an exception pending as a singleShot callable can
        timer = QTimer(process)
        timer.setSingleShot(True)
        timer.timeout.connect(process.kill)
        timer.start(TIMEOUT_MS * 3)
        process.start(self._git, ["-C", self._source, *args])

    def _done(self, process, then) -> None:
        try:
            if process is not self._process:
                return                  # finished and errorOccurred both came
            self._process = None
            text = bytes(process.readAll()).decode(errors="replace").strip()
            ok = process.exitStatus() == process.ExitStatus.NormalExit and process.exitCode() == 0
            process.deleteLater()
            then(ok, text)
        except Exception as error:      # a slot of a Qt signal must not raise
            print(f"update check: {error}")

    def _fetched(self, ok: bool, text: str) -> None:
        if not ok:
            self.answered.emit(None, text.splitlines()[-1] if text else "git fetch failed")
            return
        self._run(["rev-list", "--count", "HEAD..@{u}"], self._counted)

    def _counted(self, ok: bool, text: str) -> None:
        try:
            self.answered.emit(int(text.split()[-1]) if ok else None,
                               "" if ok else (text.splitlines()[-1] if text else "git rev-list failed"))
        except (ValueError, IndexError):
            self.answered.emit(None, text or "git said no count")


def checkout_moved() -> bool:
    """The checkout's files are not what this SMAPpy started with."""
    started = updates.started_at()
    return started is not None and updates.head(updates.checkout_source()) not in (None, started)


# where `updates.update_command` has none: an installer it does not know,
# and no pip to fall back on
NO_COMMAND = ("SMAPpy cannot tell how it was installed here, and this environment "
              "has no pip: update it with the tool that installed it")


def by_hand() -> str:
    """The end of a failure's message: the command to run, or why there is none."""
    command = updates.update_command()
    return f"To try by hand, close SMAPpy and run:\n{command}" if command else NO_COMMAND + "."


def message(newest: Optional[str], error: str = "", installed: Optional[str] = None,
            restart: bool = False) -> str:
    """What the dialog says, as rich text."""
    installed = installed or updates.installed()
    if newest is None:
        return (f"Could not ask PyPI for the newest version: {error or 'no answer'}.<br>"
                f"You have SMAPpy {installed}; the newest is listed at "
                f'<a href="{updates.PYPI_PAGE}">{updates.PYPI_PAGE}</a>.')
    if not updates.is_newer(newest, installed):
        return f"SMAPpy {installed} is the newest version."
    changes = (f'<a href="{updates.changes_url(installed, newest)}">'
               f'What changed since {installed}</a>')
    command = updates.update_command()
    if not command:
        return (f"<b>SMAPpy {newest} is available</b>; you have {installed}.<br><br>"
                f"{NO_COMMAND}.<br><br>{changes}")
    how = ("<i>Update and restart</i> closes SMAPpy (close any other SMAPpy windows "
           "first), installs it and starts it again. Or close SMAPpy and run this in a "
           "terminal" if restart else "To update, close SMAPpy and run this in a terminal")
    return (f"<b>SMAPpy {newest} is available</b>; you have {installed}.<br><br>"
            f"{how} (Copy puts it on the clipboard):"
            f"<pre>{_escape(command)}</pre>{changes}")


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def show_result(parent: QWidget, newest: Optional[str], error: str = "",
                on_update=None) -> None:
    """The answer; with a newer release, *Copy command*, and *Update and
    restart* when there is an `on_update` and the install can be run here."""
    newer = newest is not None and updates.is_newer(newest, updates.installed())
    restart = newer and on_update is not None and install_commands() is not None
    box = QMessageBox(parent)
    box.setWindowTitle("Check for updates")
    box.setTextFormat(Qt.RichText)
    box.setTextInteractionFlags(Qt.TextBrowserInteraction)   # links open; the command selects
    box.setText(message(newest, error, restart=restart))
    update = box.addButton("Update and restart", QMessageBox.AcceptRole) if restart else None
    copy = (box.addButton("Copy command", QMessageBox.ActionRole)
            if newer and updates.update_command() else None)
    box.addButton(QMessageBox.Close)
    if update is not None:
        box.setDefaultButton(update)
    box.exec()
    if copy is not None and box.clickedButton() is copy:
        QApplication.clipboard().setText(updates.update_command())
    elif update is not None and box.clickedButton() is update:
        on_update()


def show_checkout_result(parent: QWidget, behind: Optional[int], moved: bool, error: str = "",
                         on_update=None) -> None:
    """`show_result` for a checkout: new commits or changed files, with
    *Update and restart* and *Copy command*."""
    something = bool(behind) or moved
    restart = something and on_update is not None and install_commands() is not None
    command = updates.update_command() if something else ""
    box = QMessageBox(parent)
    box.setWindowTitle("Check for updates")
    box.setTextFormat(Qt.RichText)
    box.setTextInteractionFlags(Qt.TextBrowserInteraction)
    box.setText(updates.checkout_message(behind, moved, error, command, restart))
    update = box.addButton("Update and restart", QMessageBox.AcceptRole) if restart else None
    copy = box.addButton("Copy command", QMessageBox.ActionRole) if command else None
    box.addButton(QMessageBox.Close)
    if update is not None:
        box.setDefaultButton(update)
    box.exec()
    if copy is not None and box.clickedButton() is copy:
        QApplication.clipboard().setText(command)
    elif update is not None and box.clickedButton() is update:
        on_update()


class Updates(QObject):
    """The menu item's check and the automatic one, for one window.

    A newer release, found now or by an earlier start, is a button at the
    right of the window's status bar -- there until the window closes, where
    a status message would be gone at the next one -- which opens the dialog.
    """

    def __init__(self, window, url: str = updates.PYPI_JSON):
        super().__init__(window)
        self.window = window
        # a checkout follows its branch, not PyPI's releases (`updates`, "a checkout")
        self.checkout = updates.how_installed() == "checkout"
        if self.checkout:
            self.checker = CheckoutChecker(self)
            self.checker.answered.connect(self._checkout_answered)
        else:
            self.checker = UpdateChecker(self, url)
            self.checker.answered.connect(self._answered)
        self.behind: Optional[int] = 0
        self.asked = False              # the menu's check: answer whatever it is
        self.button: Optional[QPushButton] = None
        self.newest: Optional[str] = None

    def check_now(self) -> None:
        self.asked = True
        self.window.statusBar().showMessage(
            "asking git for new commits..." if self.checkout
            else "asking PyPI for the newest version...", 5000)
        self.checker.check()

    def start(self) -> None:
        """At startup: how an update before it went, what an earlier check
        found, and a check again if one is due."""
        self._after(0, self.report_last_update)
        if self.checkout:
            updates.note_start()
        newer = None if self.checkout else updates.known_newer()
        if newer:
            note("offered at start", newest=newer)
            self._offer(newer)
        if updates.due():
            self._after(START_DELAY_MS, self.checker.check)

    def _after(self, ms: int, slot) -> None:
        """A timer's signal rather than `QTimer.singleShot` with a callable,
        which crashes PySide if the callable raises (CLAUDE.md)."""
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(ms)
        timer.timeout.connect(slot)
        timer.start()

    def update_and_restart(self) -> None:
        """Hand the install to `smappy.updater` and quit; it starts SMAPpy again.

        The window is asked first, as quitting asks (a changed table), and
        once it has agreed it is not asked again by the quit itself
        (`leaving`).  If the helper cannot be started, nothing has closed.
        """
        install = install_commands()
        if install is None:
            note("no command", how=updates.how_installed())
            return
        # a uv too old for the command fails after SMAPpy has closed, or
        # installs PyPI's torch over the card's: said here, before anything
        too_old = updater.uv_too_old(install[0][0]) if updates.how_installed() == "uv tool" else None
        if too_old:
            note("refused", why=too_old)
            QMessageBox(QMessageBox.Warning, "Update and restart",
                        f"{too_old}. Update uv first:\n{updates.UV_UPDATE}\n\n"
                        "then use Update and restart again.", QMessageBox.Close, self.window).exec()
            return
        if not self.window.may_close():
            note("cancelled", why="the window was not closed")
            return
        try:
            plan = updater.write_plan(updater.new_plan_folder(), install,
                                      updater.relaunch_command(sys.executable),
                                      updates.result_file(), updates.log_file(),
                                      updates.installed(),
                                      checks=updater.torch_check(sys.executable),
                                      from_commit=(updates.started_at() or
                                                   updates.head(updates.checkout_source()))
                                      if self.checkout else None)
            updater.start_helper(plan)
        except OSError as error:
            note("could not start", error=str(error))
            QMessageBox.warning(self.window, "Update and restart",
                                f"Could not start the update: {error}\n\n{by_hand()}")
            return
        note("started", how=updates.how_installed(), command=" ".join(install[-1]))
        self.window.leaving = True
        QApplication.quit()

    def report_last_update(self) -> None:
        """What the last *Update and restart* did: a line in the status bar
        when it worked, a window with the end of pip's output when not."""
        try:
            done = updates.last_update()
            if done is None:
                return
            # the result file is gone once read: the usage log keeps what it said
            note("result", **{key: done.get(key) for key in
                              ("ok", "lost", "code", "command", "from_version", "from_commit")},
                 error=updates.log_error() if not done.get("ok") else "")
            before, now = done.get("from_version") or "?", updates.installed()
            if done.get("from_commit") and done.get("ok") and not done.get("lost"):
                # a checkout: its version need not move, its commit says it
                after = updates.head(updates.checkout_source())
                said = (f"SMAPpy updated: the checkout went from {done['from_commit'][:8]} "
                        f"to {after[:8]}" if after and after != done["from_commit"]
                        else "SMAPpy restarted on the checkout as it is")
                self.window.statusBar().showMessage(said, 20000)
                return
            if done.get("lost"):
                # the install worked and took something with it (issue 189)
                box = QMessageBox(QMessageBox.Warning, "Update and restart",
                                  updates.lost_message(done["lost"], before, now),
                                  QMessageBox.Close, self.window)
                box.setInformativeText(f"The whole output is in {done.get('log')}.")
                box.setDetailedText(updates.log_tail())
                box.exec()
                return
            if done.get("ok") and updates.is_newer(now, before):
                self.window.statusBar().showMessage(f"SMAPpy updated from {before} to {now}", 20000)
                if self.button is not None and not updates.known_newer():
                    self.button.hide()
                return
            what = ("The update ran, but this is still SMAPpy " + now
                    if done.get("ok") else "The update failed; this is still SMAPpy " + now)
            box = QMessageBox(QMessageBox.Warning, "Update and restart",
                              f"{what}.", QMessageBox.Close, self.window)
            # what to do first, then what the installer said, then the log
            ok = bool(done.get("ok"))
            parts = [updates.failure_advice(ok), "" if ok else updates.log_error(),
                     f"The whole output is in {done.get('log')}. {by_hand()}"]
            box.setInformativeText("\n\n".join(part for part in parts if part))
            box.setDetailedText(updates.log_tail())
            box.exec()
        except Exception as error:      # a timer's slot must not raise
            print(f"update report: {error}")

    def _answered(self, newest, error: str) -> None:
        asked, self.asked = self.asked, False
        note("check", newest=newest, error=error, asked=asked)
        if newest is not None and updates.is_newer(newest, updates.installed()):
            self._offer(newest)
        if asked:
            show_result(self.window, newest, error, self.update_and_restart)

    def _checkout_answered(self, behind, error: str) -> None:
        """A checkout's check: new commits upstream, or files changed under
        this SMAPpy (a landing fast-forwards the checkout), offered as a
        release is; said in a dialog only when asked."""
        try:
            asked, self.asked = self.asked, False
            try:
                updates.remember(None)
            except OSError:
                pass
            moved = checkout_moved()
            note("check", behind=behind, moved=moved, error=error, asked=asked)
            self.behind = behind
            if behind or moved:
                self._offer_checkout(behind or 0, moved)
            if asked:
                show_checkout_result(self.window, behind, moved, error, self.update_and_restart)
        except Exception as e:          # a slot of a Qt signal must not raise
            print(f"update check: {e}")

    def _offer_checkout(self, behind: int, moved: bool) -> None:
        self._button()
        self.button.setText(f"{behind} new commit{'s' if behind != 1 else ''}" if behind
                            else "restart to use the updated checkout")
        self.button.setToolTip("the checkout's branch has moved on, or its files have "
                               "changed since SMAPpy started: click to update")
        self.button.show()

    def _button(self) -> None:
        if self.button is not None:
            return
        self.button = QPushButton()
        self.button.setFlat(True)
        self.button.setStyleSheet("color: palette(link); padding: 0 6px")
        self.button.clicked.connect(self._button_clicked)
        self.window.statusBar().addPermanentWidget(self.button)

    def _button_clicked(self) -> None:
        note("offer opened", newest=self.newest, behind=self.behind if self.checkout else None)
        if self.checkout:
            show_checkout_result(self.window, self.behind, checkout_moved(), "",
                                 self.update_and_restart)
        else:
            show_result(self.window, self.newest, on_update=self.update_and_restart)

    def _offer(self, newest: str) -> None:
        self.newest = newest
        self._button()
        self.button.setText(f"SMAPpy {newest} is available")
        self.button.setToolTip("a newer version is on PyPI: click for how to update")
