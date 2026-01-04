import gi
gi.require_version('Wnck', '3.0')
from gi.repository import Wnck


def get_winlist():
    """
    Get the window list and the active workspace.
    """
    scr = Wnck.Screen.get_default()
    scr.force_update()
    windows = scr.get_windows()
    active_wspace = scr.get_active_workspace()

    return windows, active_wspace

wlist, active_wspace = get_winlist()

for w in wlist:
    if w.is_visible_on_workspace(active_wspace):
        print(w.get_name())