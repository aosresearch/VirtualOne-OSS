// Actions that choose between the control socket and adb.
import { ANDROID_KEYS, pressAndroidKey, screencap } from './adb.js';
import type { Context } from './context.js';
import { Dm2qError, toDm2qError, usage } from './errors.js';
import { asScreenshot, pressSideKey, screenshot, type Screenshot, type SideKey } from './phone.js';

/** The phone's real buttons go through the control socket, the others are Android key events. */
const SIDE_KEYS: Record<string, SideKey> = { power: 'power', volume_up: 'volup', volume_down: 'voldown' };
export const KEY_NAMES = [...Object.keys(SIDE_KEYS), ...Object.keys(ANDROID_KEYS)];

export async function pressKey(ctx: Context, key: string, holdMs?: number): Promise<void> {
  if (Object.hasOwn(SIDE_KEYS, key)) return pressSideKey(ctx, SIDE_KEYS[key]!, holdMs);
  if (!Object.hasOwn(ANDROID_KEYS, key)) throw usage(`Unknown key. Choose from: ${KEY_NAMES.join(', ')}.`);
  if (holdMs !== undefined) throw usage('Only power, volume_up and volume_down can be held.');
  return pressAndroidKey(ctx, key);
}

export type Capture = Screenshot & { source: 'control-socket' | 'adb' };
/** Uses the control socket. Over TCP without a shared directory the picture cannot be fetched that way, so adb takes it. */
export async function capture(ctx: Context): Promise<Capture> {
  try { return { ...await screenshot(ctx), source: 'control-socket' }; } catch (error) {
    if (!(error instanceof Dm2qError) || error.code !== 'SHARED_DIR_REQUIRED') throw error;
    try { return { ...asScreenshot(await screencap(ctx)), source: 'adb' }; } catch (second) {
      throw new Dm2qError('SHARED_DIR_REQUIRED', `${error.message} Taking the picture with adb also failed: ${toDm2qError(second).message}`);
    }
  }
}
