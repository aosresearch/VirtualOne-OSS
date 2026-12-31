#pragma once

namespace HostKeyboard
{
    void SendKeyEvent(int androidKeyCode);
    void SendText(const char* text);
    void Shutdown();
}
