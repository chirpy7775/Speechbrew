/* Speechbrew.exe: starts runtime\python\pythonw.exe -E -s app\main.py <arguments>.
   Paths are relative to the exe itself, so the folder can be moved. */
#include <windows.h>
#include <shellapi.h>
#include <wchar.h>

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE prev, PWSTR args, int show) {
    static wchar_t dir[32768], python[32768], cmd[65536];
    (void)inst; (void)prev; (void)show;
    GetModuleFileNameW(NULL, dir, 32000);
    *wcsrchr(dir, L'\\') = 0;
    swprintf(python, 32768, L"%ls\\runtime\\python\\pythonw.exe", dir);
    if (wcslen(args) > 32000) args = L"";
    swprintf(cmd, 65536, L"\"%ls\" -E -s \"%ls\\app\\main.py\" %ls", python, dir, args);
    STARTUPINFOW si = { .cb = sizeof si };
    PROCESS_INFORMATION pi;
    if (!CreateProcessW(python, cmd, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi)) {
        MessageBoxW(NULL, L"The runtime folder is missing next to the program.\n"
                          L"Move the whole Speechbrew folder, not just the exe.",
                    L"Speechbrew", MB_ICONERROR);
        return 1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}
