import ctypes
from ctypes import wintypes


user32 = ctypes.WinDLL("user32", use_last_error=True)

SWP_NOSIZE = 0x0001
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
GW_HWNDNEXT = 2
SW_MINIMIZE = 6
SPI_GETWORKAREA = 0x0030

user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetWindow.restype = wintypes.HWND
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.SetForegroundWindow.restype = wintypes.BOOL
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetWindowRect.restype = wintypes.BOOL
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.SetWindowPos.argtypes = [
    wintypes.HWND, wintypes.HWND,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.UINT,
]
user32.SetWindowPos.restype = wintypes.BOOL
user32.IsWindow.argtypes = [wintypes.HWND]
user32.IsWindow.restype = wintypes.BOOL
user32.IsZoomed.argtypes = [wintypes.HWND]
user32.IsZoomed.restype = wintypes.BOOL
user32.IsIconic.argtypes = [wintypes.HWND]
user32.IsIconic.restype = wintypes.BOOL
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.ShowWindow.restype = wintypes.BOOL
user32.GetSystemMetrics.argtypes = [ctypes.c_int]
user32.GetSystemMetrics.restype = ctypes.c_int
user32.SystemParametersInfoW.argtypes = [
    wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT
]
user32.SystemParametersInfoW.restype = wintypes.BOOL


def get_work_area() -> tuple[int, int, int, int]:
    """Return the primary monitor work area, excluding the taskbar."""
    rect = wintypes.RECT()
    if user32.SystemParametersInfoW(
        SPI_GETWORKAREA, 0, ctypes.byref(rect), 0
    ):
        return rect.left, rect.top, rect.right, rect.bottom

    return 0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def get_foreground_window():
    """Return (handle, rect, title) for the currently active window."""
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return None

    title_length = user32.GetWindowTextLengthW(hwnd)
    title_buffer = ctypes.create_unicode_buffer(title_length + 1)
    user32.GetWindowTextW(hwnd, title_buffer, len(title_buffer))
    title = title_buffer.value

    # Never grab the OpenCV preview window itself.
    if not title or "GestureControl" in title:
        return None

    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None

    return hwnd, rect, title


def get_snap_zone(hwnd, edge_margin: int = 55):
    """Detect only deliberate edge/corner positions; ignore top/bottom center."""
    if not hwnd or not user32.IsWindow(hwnd):
        return None

    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None

    left, top, right, bottom = get_work_area()
    work_width = right - left
    work_height = bottom - top
    half_x = left + work_width // 2
    half_y = top + work_height // 2

    # Compare the window's top-left corner with the four quarter-screen
    # anchor positions. This avoids treating a centered window that merely
    # touches the top or bottom edge as a snap target.
    near_left_column = abs(rect.left - left) <= edge_margin
    near_right_column = abs(rect.left - half_x) <= edge_margin
    near_top_row = abs(rect.top - top) <= edge_margin
    near_bottom_row = abs(rect.top - half_y) <= edge_margin

    if near_top_row and near_left_column:
        return "top_left"
    if near_top_row and near_right_column:
        return "top_right"
    if near_bottom_row and near_left_column:
        return "bottom_left"
    if near_bottom_row and near_right_column:
        return "bottom_right"

    # Side halves are selected only when the window is near a side anchor
    # and vertically away from both corner rows.
    if near_left_column and rect.top > top + edge_margin and rect.bottom < bottom - edge_margin:
        return "left"
    if near_right_column and rect.top > top + edge_margin and rect.bottom < bottom - edge_margin:
        return "right"

    return None

def get_release_action(hwnd, edge_margin: int = 70):
    """Return 'minimize', 'maximize', or None based on the released window position."""
    if not hwnd or not user32.IsWindow(hwnd):
        return None

    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None

    left, top, right, bottom = get_work_area()
    center_x = (rect.left + rect.right) // 2
    center_y = (rect.top + rect.bottom) // 2
    work_width = right - left
    work_height = bottom - top

    # Releasing at the bottom-center minimizes the window. Corner positions
    # are handled separately by get_snap_zone() before this function is called.
    horizontal_center = left + work_width * 0.30 <= center_x <= left + work_width * 0.70
    if rect.bottom >= bottom - edge_margin and horizontal_center:
        return "minimize"

    # Releasing in the central area maximizes the window.
    central_x = left + work_width * 0.30 <= center_x <= left + work_width * 0.70
    central_y = top + work_height * 0.25 <= center_y <= top + work_height * 0.75
    if central_x and central_y:
        return "maximize"

    return None


def apply_release_action(hwnd, action: str) -> bool:
    """Apply a standard Windows minimize/maximize action."""
    if not hwnd or not user32.IsWindow(hwnd):
        return False

    if action == "minimize":
        # Find the next eligible top-level window in the z-order before
        # minimizing, so it can receive focus just like in a normal minimize.
        next_window = user32.GetWindow(hwnd, GW_HWNDNEXT)
        while next_window:
            if user32.IsWindowVisible(next_window) and not user32.IsIconic(next_window):
                title_length = user32.GetWindowTextLengthW(next_window)
                title_buffer = ctypes.create_unicode_buffer(title_length + 1)
                user32.GetWindowTextW(next_window, title_buffer, len(title_buffer))
                title = title_buffer.value
                if title and "GestureControl" not in title:
                    break
            next_window = user32.GetWindow(next_window, GW_HWNDNEXT)

        user32.ShowWindow(hwnd, SW_MINIMIZE)
        if next_window:
            user32.SetForegroundWindow(next_window)
        return True
    if action == "maximize":
        user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
        return True
    return False


def get_snap_rect(zone: str):
    """Return (x, y, width, height) for a snap zone."""
    left, top, right, bottom = get_work_area()
    width = right - left
    height = bottom - top
    half_width = width // 2
    half_height = height // 2

    rectangles = {
        "left": (left, top, half_width, height),
        "right": (left + half_width, top, width - half_width, height),
        "top_left": (left, top, half_width, half_height),
        "top_right": (left + half_width, top, width - half_width, half_height),
        "bottom_left": (left, top + half_height, half_width, height - half_height),
        "bottom_right": (
            left + half_width, top + half_height,
            width - half_width, height - half_height,
        ),
    }
    return rectangles.get(zone)


def snap_window(hwnd, zone: str) -> bool:
    """Resize and position a window in the selected snap zone."""
    if not hwnd or not user32.IsWindow(hwnd):
        return False

    target = get_snap_rect(zone)
    if target is None:
        return False

    x, y, width, height = target
    return bool(user32.SetWindowPos(
        hwnd, None, x, y, width, height,
        SWP_NOZORDER | SWP_NOACTIVATE,
    ))


def move_window(hwnd, x: int, y: int) -> bool:
    """Move a window without resizing it or changing its z-order."""
    if not hwnd or not user32.IsWindow(hwnd):
        return False

    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return False

    width = rect.right - rect.left
    height = rect.bottom - rect.top
    left, top, right, bottom = get_work_area()

    # Keep the whole dragged window inside the usable desktop area.
    x = max(left, min(x, right - width))
    y = max(top, min(y, bottom - height))

    return bool(user32.SetWindowPos(
        hwnd, None, x, y, 0, 0,
        SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE,
    ))


def prepare_window_for_drag(hwnd):
    """Restore a window if needed, resize it to a quarter-screen, and return its new rect."""
    if not hwnd or not user32.IsWindow(hwnd):
        return None

    # A maximized/minimized window must be restored before resizing.
    if user32.IsZoomed(hwnd) or user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE

    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None

    left, top, right, bottom = get_work_area()
    work_width = right - left
    work_height = bottom - top
    quarter_width = max(320, work_width // 2)
    quarter_height = max(240, work_height // 2)

    # Keep the current top-left as the drag anchor, but keep the whole
    # quarter-sized window inside the work area.
    x = max(left, min(rect.left, right - quarter_width))
    y = max(top, min(rect.top, bottom - quarter_height))

    if not user32.SetWindowPos(
        hwnd, None, x, y, quarter_width, quarter_height,
        SWP_NOZORDER | SWP_NOACTIVATE,
    ):
        return None

    updated_rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(updated_rect)):
        return None
    return updated_rect
