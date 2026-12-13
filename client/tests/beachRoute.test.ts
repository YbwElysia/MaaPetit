import { describe, expect, it } from 'vitest';
import { layoutBeachRoute, parseBeachRoute, type BeachRoute } from '@/utils/beachRoute';

const example: BeachRoute = {
  updated: 1700000000000, running: true, elapsed: 91, heading: 90, phase: 'chase', state: 'moving',
  points: [[0, 0, 'patrol', 0], [0, 10, 'patrol', 30], [10, 10, 'detour', 52], [10, 15, 'chase', 90]],
  stalls: [[0, 10, 30], [10, 10, 55]],
};

describe('coastal route', () => {
  it('keeps phase transitions connected and preserves proportions', () => {
    expect(parseBeachRoute(example)).toEqual(example);
    const plot = layoutBeachRoute(example, false, 500, 230);
    expect(plot.lines.map(p => p.phase)).toEqual(['patrol', 'detour', 'chase']);
    expect(plot.lines[1].path.slice(1).split(' ')[0]).toBe(plot.lines[0].path.split('L')[1]);
    expect(plot.start!.y - plot.stalls[0].y).toBeCloseTo(plot.current.x - plot.start!.x);
    expect(plot.current.y).toBeLessThan(plot.start!.y);
  });

  it('filters old stalls and does not invent a start in the recent window', () => {
    const recent = layoutBeachRoute(example, true, 500, 230);
    expect(recent.start).toBeNull();
    expect(recent.stalls.map(p => p.time)).toEqual([55]);
    expect(recent.lines.map(p => p.phase)).toEqual(['chase']);
    const paused = layoutBeachRoute({ ...example, elapsed: 300 }, true, 500, 230);
    expect(paused.current).toEqual({ x: 250, y: 115 });
    expect(paused.lines).toHaveLength(0);
  });

  it('rejects incomplete, unbounded and non-finite data', () => {
    for (const patch of [
      { points: [] }, { heading: Infinity }, { points: [[0, 0, 'other', 0]] },
      { stalls: [[0, null, 1]] }, { points: Array(1201).fill(example.points[0]) },
    ]) expect(parseBeachRoute({ ...example, ...patch })).toBeNull();
    expect(parseBeachRoute(null)).toBeNull();
  });
});
