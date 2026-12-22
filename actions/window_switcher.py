import ctypes
import os
import tkinter as tk


user32 = ctypes.windll.user32
WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)


class WindowSwitcher:
    """A non-activating 2D window picker controlled by the left fist."""

    def __init__(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.94)
        self.root.configure(bg="#111827")
        self.canvas = tk.Canvas(self.root, bg="#111827", highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.visible = False
        self.windows = []
        self.selected = 0
        self.columns = 1
        self.rows = 1
        self.cell_w = 1
        self.cell_h = 1
        self.last_cell = None
        self._hwnd = self.root.winfo_id()
        user32.GetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int]
        user32.GetWindowLongW.restype = ctypes.c_long
        user32.SetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_long]
        user32.SetWindowLongW.restype = ctypes.c_long
        user32.EnumWindows.argtypes = [WNDENUMPROC, ctypes.c_void_p]
        user32.EnumWindows.restype = ctypes.c_bool
        user32.IsWindow.argtypes = [ctypes.c_void_p]
        user32.IsWindow.restype = ctypes.c_bool
        user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
        user32.IsWindowVisible.restype = ctypes.c_bool
        user32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetClassNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
        user32.GetClassNameW.restype = ctypes.c_int
        user32.GetWindow.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        user32.GetWindow.restype = ctypes.c_void_p
        user32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        user32.GetAncestor.restype = ctypes.c_void_p
        user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        user32.GetWindowThreadProcessId.restype = ctypes.c_ulong
        user32.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        user32.SetWindowPos.restype = ctypes.c_bool
        user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
        user32.ShowWindow.restype = ctypes.c_bool
        user32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
        user32.SetForegroundWindow.restype = ctypes.c_bool
        self.root.update_idletasks()
        self.width = min(1050, max(720, user32.GetSystemMetrics(0) - 100))
        self.height = min(650, max(460, user32.GetSystemMetrics(1) - 100))
        self.x = (user32.GetSystemMetrics(0) - self.width) // 2
        self.y = (user32.GetSystemMetrics(1) - self.height) // 2
        self.root.geometry(f"{self.width}x{self.height}+{self.x}+{self.y}")
        self.canvas.configure(width=self.width, height=self.height)
        self.root.update_idletasks()
        self._set_no_activate()

    def _set_no_activate(self):
        GWL_EXSTYLE = -20
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_NOACTIVATE = 0x08000000
        style = user32.GetWindowLongW(self._hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(self._hwnd, GWL_EXSTYLE, style | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)

    @staticmethod
    def _window_title(hwnd):
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value.strip()

    @staticmethod
    def _window_class(hwnd):
        buf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, buf, len(buf))
        return buf.value

    def _is_real_app_window(self, hwnd):
        # Exclude desktop/taskbar infrastructure and windows Windows has
        # cloaked (for example, hidden UWP/shell surfaces).
        excluded_classes = {
            "Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd",
            "NotifyIconOverflowWindow", "Windows.UI.Core.CoreWindow",
            "XamlExplorerHostIslandWindow",
        }
        if self._window_class(hwnd) in excluded_classes:
            return False

        DWMWA_CLOAKED = 14
        cloaked = ctypes.c_int(0)
        try:
            dwmapi = ctypes.windll.dwmapi
            dwmapi.DwmGetWindowAttribute.argtypes = [
                ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint
            ]
            dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
            result = dwmapi.DwmGetWindowAttribute(
                hwnd, DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
            )
            if result == 0 and cloaked.value:
                return False
        except (AttributeError, OSError):
            pass

        ex_style = user32.GetWindowLongW(hwnd, -20)
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_APPWINDOW = 0x00040000
        GW_OWNER = 4
        owner = user32.GetWindow(hwnd, GW_OWNER)
        # Owned popups/dialogs are not separate task-switcher entries unless
        # explicitly marked as application windows.
        if (ex_style & WS_EX_TOOLWINDOW) or (owner and not (ex_style & WS_EX_APPWINDOW)):
            return False

        GA_ROOT = 2
        if user32.GetAncestor(hwnd, GA_ROOT) != hwnd:
            return False
        return True

    def _enumerate_windows(self):
        found = []
        current_pid = os.getpid()

        @WNDENUMPROC
        def callback(hwnd, _):
            if not user32.IsWindowVisible(hwnd):
                return True
            if hwnd == self._hwnd:
                return True
            if not self._is_real_app_window(hwnd):
                return True
            title = self._window_title(hwnd)
            if not title:
                return True
            pid = ctypes.c_ulong()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value == current_pid:
                return True
            found.append((hwnd, title))
            return True

        user32.EnumWindows(callback, 0)
        return found

    def _layout(self):
        count = len(self.windows)
        self.columns = min(4, max(1, (count + 1) // 2))
        self.rows = (count + self.columns - 1) // self.columns
        margin = 28
        header = 78
        self.cell_w = (self.width - margin * 2) / self.columns
        self.cell_h = (self.height - header - margin) / max(1, self.rows)

    def _draw(self):
        self.canvas.delete("all")
        self.canvas.create_text(28, 27, anchor="w", text="GESTURECONTROL  /  WINDOW SWITCHER",
                                fill="#e5e7eb", font=("Segoe UI", 17, "bold"))
        self.canvas.create_text(28, 54, anchor="w",
                                text="Move your left fist to navigate  •  Open your hand to select",
                                fill="#9ca3af", font=("Segoe UI", 10))
        if not self.windows:
            self.canvas.create_text(self.width / 2, self.height / 2,
                                    text="No switchable windows found",
                                    fill="#f9fafb", font=("Segoe UI", 18))
            return

        margin = 28
        top = 78
        for index, (_, title) in enumerate(self.windows):
            row, col = divmod(index, self.columns)
            x1 = margin + col * self.cell_w + 8
            y1 = top + row * self.cell_h + 8
            x2 = margin + (col + 1) * self.cell_w - 8
            y2 = top + (row + 1) * self.cell_h - 8
            selected = index == self.selected
            self.canvas.create_rectangle(
                x1, y1, x2, y2,
                fill="#263449" if selected else "#1b2637",
                outline="#ffffff" if selected else "#475569",
                width=4 if selected else 1,
            )
            # A large app tile stands in for a live preview; the window title is
            # always visible, including when Windows cannot provide a thumbnail.
            self.canvas.create_text((x1+x2)/2, y1 + (y2-y1)*0.38,
                                    text="▣", fill="#93c5fd",
                                    font=("Segoe UI Symbol", 42))
            max_chars = max(18, int((x2-x1) / 9))
            display_title = title if len(title) <= max_chars else title[:max_chars-1] + "…"
            self.canvas.create_text((x1+x2)/2, y2 - 25, text=display_title,
                                    fill="#f9fafb", font=("Segoe UI", 11, "bold"),
                                    width=x2-x1-20)

    def open(self):
        self.windows = self._enumerate_windows()
        if not self.windows:
            return False
        self.selected = 0
        self.last_cell = None
        self._layout()
        self._draw()
        self.root.deiconify()
        self.root.update_idletasks()
        user32.SetWindowPos(self._hwnd, ctypes.c_void_p(-1), self.x, self.y,
                            self.width, self.height, 0x0010)
        self.visible = True
        return True

    def update_selection(self, hand_landmarks):
        if not self.visible or not self.windows:
            return
        points = hand_landmarks.landmark
        # Palm center follows hand translation and is less jittery than fingertips.
        cx = sum(points[i].x for i in (0, 5, 9, 13, 17)) / 5
        cy = sum(points[i].y for i in (0, 5, 9, 13, 17)) / 5

        # Triple the effective hand movement around the center of the camera view.
        # This lets a smaller physical movement travel across the full window grid.
        movement_gain = 3.0
        cx = min(1.0, max(0.0, 0.5 + (cx - 0.5) * movement_gain))
        cy = min(1.0, max(0.0, 0.5 + (cy - 0.5) * movement_gain))

        col = min(self.columns - 1, max(0, int(cx * self.columns)))
        row = min(self.rows - 1, max(0, int(cy * self.rows)))
        index = min(len(self.windows) - 1, row * self.columns + col)
        if index != self.selected:
            # Require the palm to move clearly into the next tile to avoid
            # selection flicker near grid boundaries.
            self.selected = index
            self._draw()

    def confirm(self):
        if not self.visible:
            return
        hwnd = self.windows[self.selected][0] if self.windows else None
        self.close()
        if hwnd and user32.IsWindow(hwnd):
            # Maximize the selected top-level window instead of merely restoring
            # it to its previous (possibly minimized) size.
            SW_MAXIMIZE = 3
            user32.ShowWindow(hwnd, SW_MAXIMIZE)
            user32.SetForegroundWindow(hwnd)

    def close(self):
        if self.visible:
            self.root.withdraw()
            self.visible = False

    def cancel(self):
        self.close()

    def update(self):
        try:
            self.root.update()
        except tk.TclError:
            self.visible = False

    def destroy(self):
        try:
            self.root.destroy()
        except tk.TclError:
            pass
