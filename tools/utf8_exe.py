"""Makes a finished program use UTF-8 instead of the system encoding: python utf8_exe.py <file.exe>
Without it the Nemotron engine cannot open the model if the folder's path has Russian letters."""
import ctypes
import sys
from ctypes import wintypes as w

MANIFEST = b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3"><security><requestedPrivileges>
    <requestedExecutionLevel level="asInvoker" uiAccess="false"/>
  </requestedPrivileges></security></trustInfo>
  <application xmlns="urn:schemas-microsoft-com:asm.v3"><windowsSettings>
    <activeCodePage xmlns="http://schemas.microsoft.com/SMI/2019/WindowsSettings">UTF-8</activeCodePage>
  </windowsSettings></application>
</assembly>
"""
k = ctypes.WinDLL("kernel32", use_last_error=True)
k.BeginUpdateResourceW.restype = w.HANDLE
k.BeginUpdateResourceW.argtypes = [w.LPCWSTR, w.BOOL]
k.UpdateResourceW.argtypes = [w.HANDLE, ctypes.c_void_p, ctypes.c_void_p, w.WORD, ctypes.c_char_p, w.DWORD]
k.EndUpdateResourceW.argtypes = [w.HANDLE, w.BOOL]
exe = k.BeginUpdateResourceW(sys.argv[1], False)
if not (exe and k.UpdateResourceW(exe, 24, 1, 1033, MANIFEST, len(MANIFEST)) and k.EndUpdateResourceW(exe, False)):
    raise ctypes.WinError(ctypes.get_last_error())
