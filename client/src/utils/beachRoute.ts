export const routePhases = ['patrol', 'chase', 'detour'] as const;
export const routeStates = ['idle', 'checking', 'moving', 'stalled', 'uncertain'] as const;
type Phase = (typeof routePhases)[number];
type RoutePoint = [number, number, Phase, number];
type Stall = [number, number, number];

export interface BeachRoute {
  updated: number;
  running: boolean;
  elapsed: number;
  heading: number;
  phase: Phase;
  state: (typeof routeStates)[number];
  points: RoutePoint[];
  stalls: Stall[];
}

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && Math.abs(v) < 1e8;

export function parseBeachRoute(value: unknown): BeachRoute | null {
  const data = value as BeachRoute;
  if (
    !data || typeof data.running !== 'boolean' || !Number.isSafeInteger(data.updated) ||
    !finite(data.elapsed) || !finite(data.heading) || !routeStates.includes(data.state) ||
    !routePhases.includes(data.phase) || !Array.isArray(data.points) ||
    !data.points.length || data.points.length > 1200 || !Array.isArray(data.stalls) || data.stalls.length > 64 ||
    !data.points.every(p => Array.isArray(p) && p.length === 4 && finite(p[0]) &&
      finite(p[1]) && routePhases.includes(p[2]) && finite(p[3])) ||
    !data.stalls.every(p => Array.isArray(p) && p.length === 3 && p.every(finite))
  ) return null;
  return data;
}

/** Same scale on both axes. The arrow stays visible after a minute without a valid step. */
export function layoutBeachRoute(route: BeachRoute, recent: boolean, width: number, height: number) {
  const since = recent ? route.elapsed - 60 : 0;
  const points = route.points.filter(p => p[3] >= since);
  const last = route.points[route.points.length - 1];
  if (!points.length) points.push(last);
  const stalls = route.stalls.filter(p => p[2] >= since);
  const extent = [...points, ...stalls];
  const xs = extent.map(p => p[0]);
  const ys = extent.map(p => p[1]);
  const left = Math.min(...xs), right = Math.max(...xs);
  const bottom = Math.min(...ys), top = Math.max(...ys);
  const scale = Math.min((width - 64) / Math.max(4, right - left), (height - 54) / Math.max(4, top - bottom));
  const project = ([x, y]: RoutePoint | Stall) => ({
    x: width / 2 + (x - (left + right) / 2) * scale,
    y: height / 2 - (y - (bottom + top) / 2) * scale,
  });
  const xy = (p: RoutePoint) => {
    const { x, y } = project(p);
    return x.toFixed(1) + ',' + y.toFixed(1);
  };
  const lines: { phase: Phase; path: string }[] = [];
  for (let i = 1; i < points.length; i++) {
    const phase = points[i][2];
    if (lines[lines.length - 1]?.phase !== phase) {
      lines.push({ phase, path: 'M' + xy(points[i - 1]) });
    }
    lines[lines.length - 1].path += ' L' + xy(points[i]);
  }
  return {
    lines, start: points[0] === route.points[0] ? project(points[0]) : null,
    current: project(last), stalls: stalls.map(p => ({ ...project(p), time: p[2] })),
  };
}
