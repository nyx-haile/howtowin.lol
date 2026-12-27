import type { Frame, GameEvent, GameReplay, Participant, Side } from './types';
import { TOWERS, respawnSeconds, type TowerSpot } from './rift';

export interface ChampionState {
	participant: Participant;
	x: number;
	y: number;
	level: number;
	gold: number;
	cs: number;
	hp: number;
	hpMax: number;
	mp: number;
	mpMax: number;
	/** Seconds until respawn, or 0 if alive. */
	deadFor: number;
	/** True when position comes from data at (or within 2s of) this moment, false when interpolated. */
	exact: boolean;
	/** True when HP/mana are recorded at this moment (minute mark, death, respawn). */
	vitalsExact: boolean;
}

export interface GameState {
	t: number;
	champions: ChampionState[];
	towers: (TowerSpot & { alive: boolean })[];
	goldDiff: Record<Side, number>;
	objectives: ObjectiveTimer[];
}

export interface ObjectiveTimer {
	key: 'dragon' | 'herald' | 'baron' | 'grubs';
	label: string;
	status: 'up' | 'spawning' | 'taken' | 'gone';
	/** Seconds until it spawns (status spawning). */
	inS?: number;
	takenBy?: Side;
}

function frameAt(replay: GameReplay, t: number): Frame {
	let best = replay.frames[0];
	for (const f of replay.frames) if (f.t <= t) best = f;
	return best;
}

export function participantById(replay: GameReplay, id: number): Participant | undefined {
	return replay.participants.find((p) => p.id === id);
}

const FOUNTAIN = { blue: { x: 394, y: 461 }, red: { x: 14340, y: 14390 } };
const EXACT_WINDOW_S = 2;

type Kill = Extract<GameEvent, { type: 'kill' }>;

interface Anchor {
	t: number;
	x: number;
	y: number;
	/** Riot recorded this champion here, as opposed to us placing them. */
	exact: boolean;
}

/** When a kill's victim is back, from their level when they fell. */
function respawnAt(replay: GameReplay, kill: Kill): number {
	const level = frameAt(replay, kill.t).p.find((q) => q.id === kill.victim)!.level;
	return kill.t + respawnSeconds(level, kill.t);
}

/** Generous limits on how far from a kill someone can be and still have been part of it on foot. */
const KILL_RANGE = 1500;
const TOP_SPEED = 600;

function couldBeAt(known: Anchor[], a: Anchor): boolean {
	const before = known.filter((k) => k.t <= a.t).at(-1);
	const after = known.find((k) => k.t >= a.t);
	return [before, after].every(
		(k) => !k || Math.hypot(k.x - a.x, k.y - a.y) <= KILL_RANGE + TOP_SPEED * Math.abs(k.t - a.t)
	);
}

/**
 * Positions for one champion over the whole game: every minute frame, where
 * they died, the fountain when they respawn, and kills they were part of.
 * Everything between anchors is interpolated and must be shown as approximate.
 *
 * A kill only records where the victim fell. The killer and helpers were
 * usually close by, but some abilities reach across the map (Gangplank's,
 * Karthus's), so they are placed there only if they could have walked it.
 */
function anchorsFor(replay: GameReplay, id: number): Anchor[] {
	const team = participantById(replay, id)!.team;
	const byTime = (a: Anchor, b: Anchor) => a.t - b.t;
	const kills = replay.events.filter((e): e is Kill => e.type === 'kill');
	const deaths = kills
		.filter((e) => e.victim === id)
		.map((e) => ({ x: e.x, y: e.y, from: e.t, back: respawnAt(replay, e) }));

	const known: Anchor[] = replay.frames.map((f) => {
		const p = f.p.find((q) => q.id === id)!;
		return { t: f.t, x: p.x, y: p.y, exact: true };
	});
	for (const { x, y, from, back } of deaths) {
		// Body stays where it fell until respawn, then appears at fountain.
		known.push({ t: from, x, y, exact: true });
		known.push({ t: back - 0.01, x, y, exact: true });
		known.push({ t: back, ...FOUNTAIN[team], exact: false });
	}
	known.sort(byTime);

	const helped = kills
		.filter((e) => e.killer === id || e.assists.includes(id))
		.filter((e) => !deaths.some((d) => e.t >= d.from && e.t < d.back))
		.map((e) => ({ t: e.t, x: e.x, y: e.y, exact: false }))
		.filter((a) => couldBeAt(known, a));
	return [...known, ...helped].sort(byTime);
}

const anchorCache = new WeakMap<GameReplay, Map<number, Anchor[]>>();
function cachedAnchors(replay: GameReplay, id: number): Anchor[] {
	let m = anchorCache.get(replay);
	if (!m) anchorCache.set(replay, (m = new Map()));
	let a = m.get(id);
	if (!a) m.set(id, (a = anchorsFor(replay, id)));
	return a;
}

function positionAt(replay: GameReplay, id: number, t: number) {
	const anchors = cachedAnchors(replay, id);
	let prev = anchors[0];
	let next = anchors[anchors.length - 1];
	for (const a of anchors) {
		if (a.t <= t) prev = a;
		if (a.t >= t) {
			next = a;
			break;
		}
	}
	const exact = [prev, next].some((a) => a.exact && Math.abs(a.t - t) <= EXACT_WINDOW_S);
	if (next.t === prev.t) return { x: prev.x, y: prev.y, exact };
	const k = (t - prev.t) / (next.t - prev.t);
	return { x: prev.x + (next.x - prev.x) * k, y: prev.y + (next.y - prev.y) * k, exact };
}

/**
 * Reconstruct the board at second t: positions (exact at anchors,
 * interpolated between), HP/mana (exact at minute marks; between marks the
 * last recorded value, flagged not exact), deaths and respawns, towers,
 * objective clocks.
 */
export function stateAt(replay: GameReplay, t: number): GameState {
	const frame = frameAt(replay, t);
	const onMark = Math.abs(t - frame.t) <= EXACT_WINDOW_S;
	const deaths = replay.events
		.filter((e): e is Kill => e.type === 'kill' && e.t <= t)
		.map((e) => ({ victim: e.victim, back: respawnAt(replay, e) }));

	const champions = replay.participants.map((participant) => {
		const fp = frame.p.find((p) => p.id === participant.id)!;
		const pos = positionAt(replay, participant.id, t);
		const lastBack = deaths.filter((d) => d.victim === participant.id).at(-1)?.back ?? 0;
		const deadFor = Math.max(0, lastBack - t);
		const respawned = lastBack <= t && lastBack > frame.t;
		let hp = fp.hp;
		let mp = fp.mp;
		let vitalsExact = onMark;
		if (deadFor > 0) {
			hp = 0;
			vitalsExact = true;
		} else if (respawned) {
			// Respawned since the last minute mark: full HP and mana.
			hp = fp.hpMax;
			mp = fp.mpMax;
			vitalsExact = t - lastBack <= EXACT_WINDOW_S;
		}
		return {
			participant,
			x: pos.x,
			y: pos.y,
			level: fp.level,
			gold: fp.gold,
			cs: fp.cs,
			hp,
			hpMax: fp.hpMax,
			mp,
			mpMax: fp.mpMax,
			deadFor,
			exact: deadFor > 0 || pos.exact,
			vitalsExact
		};
	});

	const fallen = new Set(
		replay.events
			.filter((e) => e.type === 'building' && e.t <= t)
			.map((e) => {
				const b = e as Extract<GameEvent, { type: 'building' }>;
				return nearestTower(b.x, b.y)?.id;
			})
	);
	const towers = TOWERS.map((tw) => ({ ...tw, alive: !fallen.has(tw.id) }));

	const gold = { blue: 0, red: 0 };
	for (const c of champions) gold[c.participant.team] += c.gold;

	return {
		t,
		champions,
		towers,
		goldDiff: { blue: gold.blue - gold.red, red: gold.red - gold.blue },
		objectives: objectiveClocks(replay, t)
	};
}

function nearestTower(x: number, y: number): TowerSpot | undefined {
	let best: TowerSpot | undefined;
	let bestD = Infinity;
	for (const tw of TOWERS) {
		const d = Math.hypot(tw.x - x, tw.y - y);
		if (d < bestD) {
			bestD = d;
			best = tw;
		}
	}
	return bestD < 800 ? best : undefined;
}

/**
 * Patch-14 spawn rules: dragon 5:00 then +5:00, Elder +6:00 once a team has its
 * fourth dragon, grubs 5:00–13:45, Herald 14:00, Baron 20:00 then +6:00.
 */
function objectiveClocks(replay: GameReplay, t: number): ObjectiveTimer[] {
	const taken = (monster: string) =>
		replay.events.filter(
			(e): e is Extract<GameEvent, { type: 'objective' }> =>
				e.type === 'objective' && e.monster === monster && e.t <= t
		);

	const drakes = taken('DRAGON');
	const lastDrake = drakes.at(-1);
	const elder = (['blue', 'red'] as const).some(
		(side) => drakes.filter((d) => d.team === side && d.sub !== 'ELDER_DRAGON').length >= 4
	);
	const nextDrake = lastDrake ? lastDrake.t + (elder ? 360 : 300) : 300;
	const drakeLabel = elder ? 'Elder Dragon' : 'Dragon';
	const dragon: ObjectiveTimer =
		t >= nextDrake
			? { key: 'dragon', label: drakeLabel, status: 'up' }
			: { key: 'dragon', label: drakeLabel, status: 'spawning', inS: nextDrake - t };

	const heraldKill = taken('RIFTHERALD').at(-1);
	const herald: ObjectiveTimer = heraldKill
		? { key: 'herald', label: 'Rift Herald', status: 'taken', takenBy: heraldKill.team }
		: t < 840
			? { key: 'herald', label: 'Rift Herald', status: 'spawning', inS: 840 - t }
			: t < 1185
				? { key: 'herald', label: 'Rift Herald', status: 'up' }
				: { key: 'herald', label: 'Rift Herald', status: 'gone' };

	const lastBaron = taken('BARON_NASHOR').at(-1);
	const nextBaron = lastBaron ? lastBaron.t + 360 : 1200;
	const baron: ObjectiveTimer =
		t < nextBaron
			? { key: 'baron', label: 'Baron', status: 'spawning', inS: nextBaron - t }
			: { key: 'baron', label: 'Baron', status: 'up' };

	return [dragon, herald, baron];
}

export function goldDiffSeries(replay: GameReplay, side: Side): { t: number; diff: number }[] {
	return replay.frames.map((f) => {
		let mine = 0;
		let theirs = 0;
		for (const p of f.p) {
			const team = participantById(replay, p.id)?.team;
			if (team === side) mine += p.gold;
			else theirs += p.gold;
		}
		return { t: f.t, diff: mine - theirs };
	});
}

export function eventsBetween(replay: GameReplay, from: number, to: number): GameEvent[] {
	return replay.events.filter((e) => e.t > from && e.t <= to);
}

export function clock(t: number): string {
	const m = Math.floor(t / 60);
	const s = Math.floor(t % 60);
	return `${m}:${s.toString().padStart(2, '0')}`;
}
