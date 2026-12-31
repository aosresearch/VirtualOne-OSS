#include "MacInput.hpp"
#include "HostKeyboard.hpp"
#include "ResetGate.hpp"
#include "Spmi.hpp"
#include "Touchscreen.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace
{
    // Standard macOS virtual keycodes (Carbon HIToolbox kVK_* values, no extra framework needed).
    constexpr std::uint16_t VK_ANSI_B            = 0x0B;
    constexpr std::uint16_t VK_ANSI_H            = 0x04;
    constexpr std::uint16_t VK_ANSI_P            = 0x23;
    constexpr std::uint16_t VK_ANSI_Q            = 0x0C;
    constexpr std::uint16_t VK_ANSI_V            = 0x09;
    constexpr std::uint16_t VK_ANSI_W            = 0x0D;
    constexpr std::uint16_t VK_RETURN            = 0x24;
    constexpr std::uint16_t VK_TAB               = 0x30;
    constexpr std::uint16_t VK_SPACE             = 0x31;
    constexpr std::uint16_t VK_DELETE            = 0x33;
    constexpr std::uint16_t VK_ESCAPE            = 0x35;
    constexpr std::uint16_t VK_ANSI_KEYPAD_ENTER = 0x4C;
    constexpr std::uint16_t VK_HOME              = 0x73;
    constexpr std::uint16_t VK_PAGE_UP           = 0x74;
    constexpr std::uint16_t VK_FORWARD_DELETE    = 0x75;
    constexpr std::uint16_t VK_END               = 0x77;
    constexpr std::uint16_t VK_PAGE_DOWN         = 0x79;
    constexpr std::uint16_t VK_LEFT_ARROW        = 0x7B;
    constexpr std::uint16_t VK_RIGHT_ARROW       = 0x7C;
    constexpr std::uint16_t VK_DOWN_ARROW        = 0x7D;
    constexpr std::uint16_t VK_UP_ARROW          = 0x7E;

    // Android KeyEvent keycodes.
    constexpr int ANDROID_KEY_HOME        = 3;
    constexpr int ANDROID_KEY_BACK        = 4;
    constexpr int ANDROID_KEY_DPAD_UP     = 19;
    constexpr int ANDROID_KEY_DPAD_DOWN   = 20;
    constexpr int ANDROID_KEY_DPAD_LEFT   = 21;
    constexpr int ANDROID_KEY_DPAD_RIGHT  = 22;
    constexpr int ANDROID_KEY_TAB         = 61;
    constexpr int ANDROID_KEY_SPACE       = 62;
    constexpr int ANDROID_KEY_ENTER       = 66;
    constexpr int ANDROID_KEY_DEL         = 67;
    constexpr int ANDROID_KEY_PAGE_UP     = 92;
    constexpr int ANDROID_KEY_PAGE_DOWN   = 93;
    constexpr int ANDROID_KEY_ESCAPE      = 111;
    constexpr int ANDROID_KEY_FORWARD_DEL = 112;
    constexpr int ANDROID_KEY_MOVE_HOME   = 122;
    constexpr int ANDROID_KEY_MOVE_END    = 123;

    int SpecialAndroidKeyCode(std::uint16_t keyCode)
    {
        switch (keyCode)
        {
            case VK_RETURN:
            case VK_ANSI_KEYPAD_ENTER: return ANDROID_KEY_ENTER;
            case VK_DELETE:            return ANDROID_KEY_DEL;
            case VK_FORWARD_DELETE:    return ANDROID_KEY_FORWARD_DEL;
            case VK_TAB:               return ANDROID_KEY_TAB;
            case VK_SPACE:             return ANDROID_KEY_SPACE;
            case VK_ESCAPE:            return ANDROID_KEY_ESCAPE;
            case VK_UP_ARROW:          return ANDROID_KEY_DPAD_UP;
            case VK_DOWN_ARROW:        return ANDROID_KEY_DPAD_DOWN;
            case VK_LEFT_ARROW:        return ANDROID_KEY_DPAD_LEFT;
            case VK_RIGHT_ARROW:       return ANDROID_KEY_DPAD_RIGHT;
            case VK_HOME:              return ANDROID_KEY_MOVE_HOME;
            case VK_END:               return ANDROID_KEY_MOVE_END;
            case VK_PAGE_UP:           return ANDROID_KEY_PAGE_UP;
            case VK_PAGE_DOWN:         return ANDROID_KEY_PAGE_DOWN;
            default:                   return 0;
        }
    }

} // namespace

static void GatedContact(double x, double y, bool down)
{
    if (!ResetGate::TryEnter()) return;
    Touchscreen::Contact(x, y, down);
    ResetGate::Leave();
}

static void GatedPowerKey(bool pressed)
{
    if (!ResetGate::TryEnter()) return;
    Spmi::SetPowerKey(pressed);
    ResetGate::Leave();
}

static void GatedVolumeUpKey(bool pressed)
{
    if (!ResetGate::TryEnter()) return;
    Spmi::SetVolumeUpKey(pressed);
    ResetGate::Leave();
}

static void GatedVolumeDownKey(bool pressed)
{
    if (!ResetGate::TryEnter()) return;
    Spmi::SetVolumeDownKey(pressed);
    ResetGate::Leave();
}

@implementation EmulatorView
- (BOOL)acceptsFirstResponder
{
    return YES;
}

- (void)SendContact:(NSEvent*)event down:(BOOL)down
{
    const NSSize image = displaySize;
    const NSRect bounds = [self bounds];
    if (image.width <= 0 || image.height <= 0 || bounds.size.width <= 0 || bounds.size.height <= 0) return;

    const double scale = std::min(bounds.size.width / image.width, bounds.size.height / image.height);
    const double width = image.width * scale;
    const double height = image.height * scale;
    const NSPoint point = [self convertPoint:[event locationInWindow] fromView:nil];
    const double x = (point.x - (bounds.size.width - width) * 0.5) / width;
    const double y = 1.0 - (point.y - (bounds.size.height - height) * 0.5) / height;
    if (!pressed && (x < 0 || x >= 1 || y < 0 || y >= 1)) return;

    contact = NSMakePoint(std::clamp(x, 0.0, 1.0) * 4095.0, std::clamp(y, 0.0, 1.0) * 4095.0);
    GatedContact(contact.x, contact.y, down);
    pressed = down;
}

- (void)mouseDown:(NSEvent*)event
{
    [[self window] makeFirstResponder:self];
    [self SendContact:event down:YES];
}

- (void)mouseDragged:(NSEvent*)event
{
    if (pressed) [self SendContact:event down:YES];
}

- (void)mouseUp:(NSEvent*)event
{
    if (pressed) [self SendContact:event down:NO];
}

- (BOOL)performKeyEquivalent:(NSEvent*)event
{
    const NSEventModifierFlags flags = [event modifierFlags] & NSEventModifierFlagDeviceIndependentFlagsMask;
    const BOOL hasControl = (flags & NSEventModifierFlagControl) != 0;
    const BOOL hasOption  = (flags & NSEventModifierFlagOption) != 0;
    const BOOL hasCommand = (flags & NSEventModifierFlagCommand) != 0;
    const std::uint16_t keyCode = [event keyCode];
    NSString* ignoringLower = [[event charactersIgnoringModifiers] lowercaseString];

    if (hasCommand && !hasControl && !hasOption)
    {
        if (keyCode == VK_ANSI_V || [ignoringLower isEqualToString:@"v"])
        {
            NSString* clip = [[NSPasteboard generalPasteboard] stringForType:NSPasteboardTypeString];
            if (clip && [clip length] > 0)
            {
                const char* utf8 = [clip UTF8String];
                if (utf8) HostKeyboard::SendText(utf8);
            }
            return YES;
        }
        if (keyCode == VK_ANSI_W || keyCode == VK_ANSI_Q || [ignoringLower isEqualToString:@"w"] || [ignoringLower isEqualToString:@"q"])
        {
            [[self window] performClose:nil];
            return YES;
        }
    }

    return [super performKeyEquivalent:event];
}

- (void)keyDown:(NSEvent*)event
{
    const NSEventModifierFlags flags = [event modifierFlags] & NSEventModifierFlagDeviceIndependentFlagsMask;
    const BOOL hasControl = (flags & NSEventModifierFlagControl) != 0;
    const BOOL hasOption  = (flags & NSEventModifierFlagOption) != 0;
    const BOOL hasCommand = (flags & NSEventModifierFlagCommand) != 0;
    const std::uint16_t keyCode = [event keyCode];
    NSString* ignoringLower = [[event charactersIgnoringModifiers] lowercaseString];

    // Hardware & system shortcuts: Ctrl + Option + P/Up/Down/H/B.
    if (hasControl && hasOption && !hasCommand)
    {
        const BOOL isPowerKey = [ignoringLower isEqualToString:@"p"] || keyCode == VK_ANSI_P;
        if (isPowerKey)
        {
            if ([event isARepeat] || powerPressed) return;
            GatedPowerKey(true);
            powerPressed = YES;
            return;
        }
        if (keyCode == VK_UP_ARROW)
        {
            if ([event isARepeat] || volumeUpPressed) return;
            GatedVolumeUpKey(true);
            volumeUpPressed = YES;
            return;
        }
        if (keyCode == VK_DOWN_ARROW)
        {
            if ([event isARepeat] || volumeDownPressed) return;
            GatedVolumeDownKey(true);
            volumeDownPressed = YES;
            return;
        }
        if (keyCode == VK_ANSI_H || [ignoringLower isEqualToString:@"h"])
        {
            if (![event isARepeat]) HostKeyboard::SendKeyEvent(ANDROID_KEY_HOME);
            return;
        }
        if (keyCode == VK_ANSI_B || [ignoringLower isEqualToString:@"b"])
        {
            if (![event isARepeat]) HostKeyboard::SendKeyEvent(ANDROID_KEY_BACK);
            return;
        }
    }

    // Standard keyboard passthrough (typing, Enter, Backspace, Tab, Esc, arrows).
    if (!hasCommand && !hasControl)
    {
        if (!hasOption)
        {
            const int androidKey = SpecialAndroidKeyCode(keyCode);
            if (androidKey != 0)
            {
                HostKeyboard::SendKeyEvent(androidKey);
                return;
            }
        }
        NSString* chars = [event characters];
        if (chars && [chars length] > 0)
        {
            const char* utf8 = [chars UTF8String];
            if (utf8)
            {
                bool hasPrintableAscii = false;
                for (const unsigned char* p = reinterpret_cast<const unsigned char*>(utf8); *p != 0; ++p)
                {
                    if (*p >= 0x20u && *p <= 0x7Eu) hasPrintableAscii = true;
                }
                if (hasPrintableAscii)
                {
                    HostKeyboard::SendText(utf8);
                    return;
                }
            }
        }
    }

    [super keyDown:event];
}

- (void)keyUp:(NSEvent*)event
{
    const std::uint16_t keyCode = [event keyCode];
    NSString* ignoringLower = [[event charactersIgnoringModifiers] lowercaseString];

    // Release hardware keys regardless of whether modifiers were released first.
    if (powerPressed && ([ignoringLower isEqualToString:@"p"] || keyCode == VK_ANSI_P))
    {
        GatedPowerKey(false);
        powerPressed = NO;
        return;
    }
    if (volumeUpPressed && keyCode == VK_UP_ARROW)
    {
        GatedVolumeUpKey(false);
        volumeUpPressed = NO;
        return;
    }
    if (volumeDownPressed && keyCode == VK_DOWN_ARROW)
    {
        GatedVolumeDownKey(false);
        volumeDownPressed = NO;
        return;
    }

    [super keyUp:event];
}

- (void)flagsChanged:(NSEvent*)event
{
    (void)event;
}

- (void)SetDisplaySize:(NSSize)size
{
    displaySize = size;
}

- (BOOL)isOpaque
{
    return YES;
}

- (void)ReleaseContact
{
    if (pressed) GatedContact(contact.x, contact.y, false);
    pressed = NO;
    if (powerPressed) GatedPowerKey(false);
    powerPressed = NO;
    if (volumeUpPressed) GatedVolumeUpKey(false);
    volumeUpPressed = NO;
    if (volumeDownPressed) GatedVolumeDownKey(false);
    volumeDownPressed = NO;
}

- (BOOL)resignFirstResponder
{
    [self ReleaseContact];
    return YES;
}
@end
