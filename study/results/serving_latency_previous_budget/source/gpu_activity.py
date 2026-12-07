"""Sample device ownership without creating another CUDA context."""

import ctypes
import os
import threading
import time


class GPUInterferenceError(RuntimeError):
    """Temporary device contention; reschedule instead of changing concurrency."""


class DeviceMemory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


class ProcessInfo(ctypes.Structure):
    # nvmlProcessInfo_t in the installed CUDA nvml.h (v3 query API).
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong),
                ("gpu_instance", ctypes.c_uint), ("compute_instance", ctypes.c_uint)]


class GPUActivity:
    def __init__(self, uuid, interval=.25):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        self._check(self.lib.nvmlInit_v2())
        self.handle = ctypes.c_void_p()
        self._check(self.lib.nvmlDeviceGetHandleByUUID(
            ("GPU-" + uuid.removeprefix("GPU-")).encode(), ctypes.byref(self.handle)))
        self.pid, self.interval = os.getpid(), interval
        self.lock = threading.Lock()
        self.history, self.error = [], None
        self.sample()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    @staticmethod
    def _check(code):
        if code:
            raise RuntimeError(f"NVML query failed with status {code}")

    def sample(self):
        with self.lock:
            count = ctypes.c_uint(64)
            processes = (ProcessInfo * 64)()
            self._check(self.lib.nvmlDeviceGetComputeRunningProcesses_v3(
                self.handle, ctypes.byref(count), processes))
            memory = DeviceMemory()
            self._check(self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(memory)))
            own, foreign = 0, []
            for p in processes[:count.value]:
                if p.pid == self.pid:
                    own = p.used
                else:
                    foreign.append(dict(pid=p.pid,used_bytes=p.used))
            record = dict(unix=time.time(),device_used_bytes=memory.used,
                          own_used_bytes=own,foreign=foreign)
            self.history.append(record)
            return record

    def _watch(self):
        while True:
            time.sleep(self.interval)
            try:
                self.sample()
            except Exception as error:
                self.error = str(error)
                return

    def since(self, started):
        self.sample()
        if self.error:
            raise RuntimeError(self.error)
        with self.lock:
            records = [r for r in self.history if r["unix"] >= started]
        return dict(pid=self.pid,interval_seconds=self.interval,samples=len(records),
                    peak_device_used_bytes=max(r["device_used_bytes"] for r in records),
                    peak_own_used_bytes=max(r["own_used_bytes"] for r in records),
                    foreign_samples=[r for r in records if r["foreign"]])

    def wait_exclusive(self, timeout=300):
        started = time.time()
        while self.sample()["foreign"]:
            if time.time()-started > timeout:
                raise GPUInterferenceError("GPU remained occupied by another process for five minutes")
            time.sleep(1)
