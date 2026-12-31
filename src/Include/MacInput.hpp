#pragma once

#import <AppKit/AppKit.h>

@interface EmulatorView : NSView
{
    BOOL pressed;
    BOOL powerPressed;
    BOOL volumeUpPressed;
    BOOL volumeDownPressed;
    NSPoint contact;
    NSSize displaySize;
}
- (void)ReleaseContact;
- (void)SetDisplaySize:(NSSize)size;
@end
