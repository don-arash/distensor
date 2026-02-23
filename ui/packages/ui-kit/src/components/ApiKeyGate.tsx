import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { KeyRound, Trash2 } from 'lucide-react';
import { Button } from './Button';
import { Card } from './Card';
import { Input } from './Input';

export interface ApiKeyGateProps {
  children: ReactNode;
  storageKey?: string;
  title?: string;
  subtitle?: string;
  validate?: (apiKey: string) => Promise<void>;
}

/**
 * A simple API-key gate for dashboards.
 *
 * This provides a UX similar to the old "login" flow, but uses an API key stored
 * in localStorage (compatible with Cloud API auth).
 */
export function ApiKeyGate({
  children,
  storageKey = 'distensor_api_key',
  title = 'Enter API key',
  subtitle = 'Paste your disTensor Cloud API key to continue.',
  validate,
}: ApiKeyGateProps) {
  const [ready, setReady] = useState(false);
  const [storedKey, setStoredKey] = useState<string>('');
  const [value, setValue] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [isValidating, setIsValidating] = useState(false);

  useEffect(() => {
    const existing = typeof window === 'undefined' ? '' : localStorage.getItem(storageKey) || '';
    setStoredKey(existing);
    setValue(existing);
    setReady(true);
  }, [storageKey]);

  const hasKey = useMemo(() => Boolean(storedKey && storedKey.trim().length > 0), [storedKey]);

  const save = async () => {
    const trimmed = value.trim();
    if (!trimmed) {
      setError('API key is required.');
      return;
    }

    setIsValidating(true);
    try {
      if (validate) {
        await validate(trimmed);
      }
      localStorage.setItem(storageKey, trimmed);
      setStoredKey(trimmed);
      setError(null);
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : 'Invalid API key (or insufficient permissions).';
      setError(msg);
      localStorage.removeItem(storageKey);
      setStoredKey('');
    } finally {
      setIsValidating(false);
    }
  };

  const clear = () => {
    localStorage.removeItem(storageKey);
    setStoredKey('');
    setValue('');
    setError(null);
  };

  if (!ready) return null;
  if (hasKey) return <>{children}</>;

  return (
    <div className="min-h-screen bg-background text-white flex items-center justify-center p-6 relative overflow-hidden">
      <div className="absolute inset-0 bg-grid-pattern opacity-30 pointer-events-none" />
      <div className="absolute top-0 left-1/2 -translate-x-1/2 w-[1000px] h-[500px] bg-primary-500/5 blur-[100px] rounded-full pointer-events-none" />

      <Card className="w-full max-w-lg relative z-10">
        <div className="flex items-start gap-4">
          <div className="h-11 w-11 rounded-xl bg-primary-500/10 border border-primary-500/20 flex items-center justify-center shrink-0">
            <KeyRound className="h-5 w-5 text-primary-300" />
          </div>
          <div className="flex-1">
            <h1 className="text-xl font-bold text-white">{title}</h1>
            <p className="text-sm text-white/60 mt-1">{subtitle}</p>
          </div>
        </div>

        <div className="mt-6 space-y-3">
          <Input
            label="API key"
            value={value}
            onChange={(e) => setValue(e.target.value)}
            placeholder="Paste API key (Bearer/X-API-Key)"
            autoFocus
          />
          {error && <p className="text-sm text-red-300">{error}</p>}
          <div className="flex items-center gap-2">
            <Button onClick={save} variant="primary" loading={isValidating} disabled={isValidating}>
              Continue
            </Button>
            <Button
              onClick={clear}
              variant="ghost"
              className="inline-flex items-center gap-2"
              disabled={isValidating}
            >
              <Trash2 className="h-4 w-4" />
              Clear
            </Button>
          </div>
          <p className="text-xs text-white/40">
            Stored locally in your browser at <code className="font-mono text-white/60">{storageKey}</code>.
          </p>
        </div>
      </Card>
    </div>
  );
}

