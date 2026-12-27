import { readFileSync } from 'node:fs';
import { expect, test } from '@playwright/test';
import { stateAt } from '../src/lib/game/replay';
import type { GameEvent, GameReplay } from '../src/lib/game/types';

const replay: GameReplay = JSON.parse(
	readFileSync(new URL('../src/lib/game/samples/NA1_5081314144.json', import.meta.url), 'utf8')
);
const TALIYAH = 2;
const GANGPLANK = 6;

function champion(r: GameReplay, t: number, id: number) {
	return stateAt(r, t).champions.find((c) => c.participant.id === id)!;
}

test('helping with a kill from across the map leaves a champion where they were', () => {
	// At 20:03 Gangplank assists with his global ultimate, over 10,000 units away.
	const kill = replay.events.find(
		(e) => e.type === 'kill' && e.t > 1200 && e.assists.includes(GANGPLANK)
	)!;
	const recorded = champion(replay, 1200, GANGPLANK);
	const drawn = champion(replay, kill.t, GANGPLANK);
	expect(Math.hypot(kill.x - recorded.x, kill.y - recorded.y)).toBeGreaterThan(10000);
	expect(Math.hypot(drawn.x - recorded.x, drawn.y - recorded.y)).toBeLessThan(1500);
});

test('a kill records where the victim was, not the killer', () => {
	// 16:39: Gangplank kills Taliyah in the Herald pit.
	const kill = replay.events.find((e) => e.type === 'kill' && e.killer === GANGPLANK && e.t > 990)!;
	expect(champion(replay, kill.t, TALIYAH).exact).toBe(true);
	expect(champion(replay, kill.t, GANGPLANK).exact).toBe(false);
	expect(champion(replay, 960, GANGPLANK).exact).toBe(true);
});

test('objective clocks restart when Baron or the fourth dragon is taken', () => {
	const take = (t: number, monster: string): GameEvent => ({
		...{ t, type: 'objective', monster, sub: null, team: 'blue', killer: TALIYAH, x: 0, y: 0 }
	});
	const events = [300, 600, 900, 1200].map((t) => take(t, 'DRAGON'));
	const game = { ...replay, events: [...events, take(1210, 'BARON_NASHOR')] };
	const clocks = (t: number) =>
		Object.fromEntries(stateAt(game, t).objectives.map((o) => [o.key, o]));

	expect(clocks(1205).baron.status).toBe('up');
	expect(clocks(1240).baron).toMatchObject({ status: 'spawning', inS: 330 });
	expect(clocks(1600).baron.status).toBe('up');
	expect(clocks(1240).dragon).toMatchObject({ label: 'Elder Dragon', inS: 320 });
});
