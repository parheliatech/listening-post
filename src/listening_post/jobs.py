"""Background jobs for long operations (SPEC §11): job handle, progress, cancel, bounded waiting."""
from __future__ import annotations

import itertools
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from listening_post.errors import LPError, NotFound


class Cancelled(Exception):
    pass


@dataclass
class Job:
    handle: str
    kind: str
    params: dict
    started: float = field(default_factory=time.time)
    finished: float | None = None
    state: str = "running"  # running | done | failed | cancelled
    progress: float = 0.0
    message: str = ""
    result: Any = None
    error: dict | None = None
    _cancel: threading.Event = field(default_factory=threading.Event, repr=False)
    _done: threading.Event = field(default_factory=threading.Event, repr=False)

    # --- called from inside the job function ---
    def report(self, progress: float, message: str = "") -> None:
        self.progress = max(0.0, min(1.0, float(progress)))
        if message:
            self.message = message
        self.check()

    def check(self) -> None:
        if self._cancel.is_set():
            raise Cancelled()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def status(self) -> dict:
        d = {"job": self.handle, "kind": self.kind, "state": self.state, "progress": round(self.progress, 3),
             "message": self.message, "elapsed_s": round((self.finished or time.time()) - self.started, 1)}
        if self.state == "done":
            d["result"] = self.result
        if self.error:
            d["error"] = self.error
        return d


class JobManager:
    def __init__(self, keep: int = 100):
        self._jobs: dict[str, Job] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._keep = keep

    def submit(self, kind: str, params: dict, fn: Callable[[Job], Any]) -> Job:
        job = Job(handle=f"job-{next(self._ids)}", kind=kind, params=params)

        def run():
            try:
                job.result = fn(job)
                job.state = "done"
                job.progress = 1.0
            except Cancelled:
                job.state = "cancelled"
            except LPError as e:
                job.state, job.error = "failed", e.to_dict()
            except Exception as e:  # report, don't crash the server
                job.state = "failed"
                job.error = {"error": "internal", "message": f"{type(e).__name__}: {e}",
                             "trace": traceback.format_exc(limit=4)}
            finally:
                job.finished = time.time()
                job._done.set()

        with self._lock:
            self._jobs[job.handle] = job
            if len(self._jobs) > self._keep:
                for h in [h for h, j in self._jobs.items() if j.state != "running"][: len(self._jobs) - self._keep]:
                    del self._jobs[h]
        threading.Thread(target=run, name=job.handle, daemon=True).start()
        return job

    def get(self, handle: str) -> Job:
        try:
            return self._jobs[handle]
        except KeyError:
            raise NotFound(f"no such job {handle}") from None

    def wait(self, job: Job, timeout_s: float) -> dict:
        job._done.wait(max(0.0, timeout_s))
        return job.status()

    def cancel(self, handle: str) -> dict:
        job = self.get(handle)
        job._cancel.set()
        job._done.wait(5)
        return job.status()

    def list(self) -> list[dict]:
        return [{k: v for k, v in j.status().items() if k != "result"} for j in self._jobs.values()]
