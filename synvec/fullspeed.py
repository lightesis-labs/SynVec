"""Xin hệ điều hành cho tiến trình này chạy đủ tốc độ. Chỉ dùng thư viện chuẩn, nạp thẳng theo đường dẫn được.

Windows 11 xếp tiến trình nền vào chế độ tiết kiệm điện (EcoQoS): thông lượng máy chủ còn chưa tới một nửa. Hệ khác
không cần làm gì.
"""
import ctypes
import os

PROCESS_POWER_THROTTLING = 4        # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
EXECUTION_SPEED = 1                 # PROCESS_POWER_THROTTLING_EXECUTION_SPEED


def full_speed():
    """Tắt việc bóp tốc độ cho tiến trình đang chạy; OSError nếu Windows từ chối."""
    if os.name != "nt":
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    state = (ctypes.c_ulong * 3)(1, EXECUTION_SPEED, 0)      # phiên bản, mục điều khiển, 0 = không bóp
    if not kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), PROCESS_POWER_THROTTLING, state,
                                          ctypes.sizeof(state)):
        raise ctypes.WinError(ctypes.get_last_error())
