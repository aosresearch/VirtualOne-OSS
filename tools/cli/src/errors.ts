/** Exit codes. `virtual shell` returns the exit code of the command on the phone instead. */
export const EXIT = { ok: 0, failure: 1, usage: 2, unreachable: 3, unavailable: 4 } as const;

export type ErrorCode =
  | 'USAGE'
  | 'FAILED'
  | 'EMULATOR_UNREACHABLE'
  | 'EMULATOR_REFUSED'
  | 'AMBIGUOUS_PHONE'
  | 'SHARED_DIR_REQUIRED'
  | 'ADB_NOT_FOUND'
  | 'ADB_UNREACHABLE'
  | 'ADB_FAILED'
  | 'TIMEOUT'
  | 'CONFLICT'
  | 'FEATURE_UNAVAILABLE_SELF_HOSTED';

export class Dm2qError extends Error {
  readonly code: ErrorCode;
  readonly details: Record<string, unknown>;

  constructor(code: ErrorCode, message: string, details: Record<string, unknown> = {}) {
    super(message);
    this.code = code;
    this.details = details;
  }

  get exitCode(): number {
    switch (this.code) {
      case 'USAGE': return EXIT.usage;
      case 'EMULATOR_UNREACHABLE':
      case 'ADB_NOT_FOUND':
      case 'ADB_UNREACHABLE': return EXIT.unreachable;
      case 'FEATURE_UNAVAILABLE_SELF_HOSTED': return EXIT.unavailable;
      default: return EXIT.failure;
    }
  }

  toJSON(): Record<string, unknown> {
    return { ...this.details, code: this.code, message: this.message };
  }
}

export const usage = (message: string): Dm2qError => new Dm2qError('USAGE', message);

export function toDm2qError(error: unknown): Dm2qError {
  if (error instanceof Dm2qError) return error;
  return new Dm2qError('FAILED', error instanceof Error ? error.message : String(error));
}
