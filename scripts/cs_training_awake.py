"""Windows: request system availability only for the lifetime of the training worker."""
import os

class TrainingAwake:
    def __init__(self):
        self.api=None
        self.active=False
    def acquire(self):
        if os.name!='nt':return False
        try:
            import ctypes
            self.api=ctypes.windll.kernel32.SetThreadExecutionState
            self.api.argtypes=[ctypes.c_uint32]
            self.api.restype=ctypes.c_uint32
            # ES_CONTINUOUS | ES_SYSTEM_REQUIRED. Display can still turn off.
            self.active=bool(self.api(0x80000001))
        except (OSError,AttributeError):self.active=False
        return self.active
    def release(self):
        if self.active:
            try:self.api(0x80000000)
            except (OSError,AttributeError):pass
            finally:self.active=False
