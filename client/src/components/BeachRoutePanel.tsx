import { useEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown, Route } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { getCacheDir, joinPath } from '@/utils/paths';
import { layoutBeachRoute, parseBeachRoute, routePhases, type BeachRoute } from '@/utils/beachRoute';

const colors = { patrol: 'var(--color-accent)', chase: '#0baf90', detour: '#9865e4' };

function elapsed(seconds: number) {
  return String(Math.floor(seconds / 60)).padStart(2, '0') + ':' +
    String(Math.floor(seconds % 60)).padStart(2, '0');
}

function RoutePlot({ route, recent }: { route: BeachRoute; recent: boolean }) {
  const { t } = useTranslation();
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(560);
  const height = 210;
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(100, entry.contentRect.width)));
    if (box.current) observer.observe(box.current);
    return () => observer.disconnect();
  }, []);
  const { start, current, lines, stalls } = useMemo(
    () => layoutBeachRoute(route, recent, width, height), [route, recent, width],
  );
  return (
    <div ref={box} className="relative border-y border-border bg-bg-canvas"
      style={{ backgroundImage: 'radial-gradient(var(--color-border-strong) 0.9px, transparent 1px)', backgroundSize: '16px 16px' }}>
      <svg width="100%" height={height} role="img" aria-label={t('beachRoute.title')}>
        {lines.map(({ phase, path }, i) => (
          <path key={i} d={path} fill="none" stroke={colors[phase]} strokeWidth="3.2"
            strokeLinecap="round" strokeLinejoin="round" />
        ))}
        {start && <circle cx={start.x} cy={start.y} r="5" fill="var(--color-bg-panel)"
          stroke="var(--color-text-primary)" strokeWidth="2.5"><title>{t('beachRoute.start')}</title></circle>}
        {stalls.map(({ x, y, time }) => (
          <g key={time} transform={`translate(${x} ${y})`}>
            <title>{t('beachRoute.stalled')} · {elapsed(time)}</title>
            {Math.hypot(x - current.x, y - current.y) < 20 ? (
              <circle r="17" stroke="#dd6e12" strokeWidth="2.5" fill="none" />
            ) : <>
              <circle r="7" fill="#dd6e12" stroke="var(--color-bg-panel)" strokeWidth="1.5" />
              <path d="M0 -3 V0.5 M0 3 V3.1" stroke="#fff" strokeWidth="1.8" strokeLinecap="round" />
            </>}
          </g>
        ))}
        <g transform={`translate(${current.x} ${current.y}) rotate(${route.heading})`}>
          <title>{t('beachRoute.current')}</title>
          <circle r="15" fill="var(--color-accent)" opacity=".15" />
          <path d="M0 -11 L8 8 L0 4 L-8 8 Z" fill="var(--color-accent)" stroke="var(--color-bg-panel)"
            strokeWidth="2" strokeLinejoin="round" />
        </g>
      </svg>
      <span className="absolute top-2 left-3 text-[11px] text-text-muted">↑ {t('beachRoute.orientation')}</span>
      <span className="absolute bottom-2 right-3 text-[11px] text-text-muted">{t('beachRoute.relative')}</span>
    </div>
  );
}

export function BeachRoutePanel({ active }: { active: boolean }) {
  const { t } = useTranslation();
  const [route, setRoute] = useState<BeachRoute | null>(null);
  const [recent, setRecent] = useState(false);
  const [collapsed, setCollapsed] = useState(false);
  const [fresh, setFresh] = useState(false);
  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    async function update() {
      try {
        const { exists, readTextFile } = await import('@tauri-apps/plugin-fs');
        const file = joinPath(await getCacheDir(), 'beachcombing-route.json');
        const next = await exists(file) ? parseBeachRoute(JSON.parse(await readTextFile(file))) : null;
        if (!cancelled) {
          setRoute(old => old && old.updated === next?.updated ? old : next);
          setFresh(Boolean(next?.running && Date.now() - next.updated < 3500));
        }
      } catch {
        // A busy or unavailable cache should never interrupt the task controls.
        if (!cancelled) setFresh(false);
      } finally {
        if (!cancelled && active) timer = window.setTimeout(update, 450);
      }
    }
    void update();
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [active]);
  const live = active && fresh;
  const state = route?.state === 'moving' ? route.phase : route?.state;
  return (
    <section className="mp-card overflow-hidden text-xs">
      <div className="flex items-center flex-wrap justify-between px-4 py-2.5 gap-2">
        <button type="button" className="inline-flex min-w-0 flex-wrap items-center gap-2 text-text-secondary"
          onClick={() => setCollapsed(!collapsed)} disabled={!route} aria-expanded={!!route && !collapsed}>
          <Route className="w-4 h-4 text-accent" />
          <span className="font-semibold text-[13px] text-text-primary">{t('beachRoute.title')}</span>
          {route && <ChevronDown className={collapsed ? 'w-3.5 h-3.5 -rotate-90' : 'w-3.5 h-3.5'} />}
          {route ? <>
            <span className="tabular-nums">{elapsed(route.elapsed)}</span>
            <span className={live ? state === 'stalled' ? 'text-warning' : 'text-accent' : 'text-text-muted'}>
              {live ? t(`beachRoute.${state}`) : t(active ? 'beachRoute.paused' : 'beachRoute.previous')}
            </span>
          </> : <span className="text-text-muted">{t('beachRoute.empty')}</span>}
        </button>
        {route && !collapsed && (
          <div className="inline-flex rounded-lg bg-bg-canvas p-0.5 border border-border">
            {(['all', 'recent'] as const).map(mode => (
              <button key={mode} type="button" aria-pressed={recent === (mode === 'recent')} onClick={() => setRecent(mode === 'recent')}
                className="px-2.5 py-1 text-text-secondary rounded-md aria-pressed:bg-bg-panel aria-pressed:text-accent aria-pressed:shadow-sm">
                {t(`beachRoute.${mode}`)}
              </button>
            ))}
          </div>
        )}
      </div>
      {route && !collapsed && <>
        <RoutePlot route={route} recent={recent} />
        <div className="flex items-center flex-wrap gap-x-4 gap-y-1 px-4 py-2.5 text-text-secondary">
          {routePhases.map(phase => (
            <span key={phase} className="inline-flex items-center gap-1.5">
              <i className="inline-block w-4 h-[3px] rounded-full" style={{ background: colors[phase] }} />
              {t(`beachRoute.${phase}`)}
            </span>
          ))}
          {(!recent || route.elapsed <= 60) && <span>○ {t('beachRoute.start')}</span>}
          <span><span className="text-accent">▲</span> {t('beachRoute.current')}</span>
          <span><span style={{ color: '#dd6e12' }}>●</span> {t('beachRoute.stalled')} · {
            recent ? route.stalls.filter(p => p[2] >= route.elapsed - 60).length : route.stalls.length
          }</span>
        </div>
      </>}
    </section>
  );
}
