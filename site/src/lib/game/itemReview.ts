import { championName } from './champions';
import { participantById } from './replay';
import type { GameReplay, Side } from './types';

/**
 * One player's item choices in one game. Written by code/item_jobs/review.py.
 * The board, the timing and the items are from Riot's data. Effects are null
 * unless the model passed its own checks and knows the game's patch.
 */
export type ItemJob =
	| 'damage'
	| 'bruiser'
	| 'pen'
	| 'flatpen'
	| 'antiheal'
	| 'armor'
	| 'mr'
	| 'health'
	| 'support';

export interface Effect {
	/** Log-odds against the job that was bought, with an 80% interval. */
	effect: number;
	low: number;
	high: number;
}

export interface ItemOption {
	job: ItemJob;
	label: string;
	/** How often this champion's players pick this job here. */
	share: number;
	comparable: number;
	effect: Effect | null;
	items: { id: number; name: string }[];
}

/** One row of the scoreboard at the pause. */
export interface ScoreRow {
	id: number;
	armor: number;
	mr: number;
	/** Life steal, omnivamp and the like, added up, in percent. */
	vamp: number;
	/** Damage to champions so far. */
	physical: number;
	magic: number;
	/** Unspent gold. */
	pocket: number;
	/** Bought and still held. Riot doesn't log free items, like boots from runes. */
	items: { id: number; name: string }[];
}

export interface ItemMoment {
	/** Minute mark the replay pauses on, in seconds. */
	t: number;
	boughtAt: number;
	slot: number;
	item: { id: number; name: string };
	job: ItemJob;
	verdict: 'clear' | 'close' | 'thin' | 'unproven';
	reason: 'model' | 'patch' | null;
	best: ItemJob | null;
	options: ItemOption[];
	situation: {
		enemy_physical_share: number;
		enemy_armor: number;
		enemy_mr: number;
		enemy_health: number;
		enemy_sustain: number;
		own_armor: number;
		own_mr: number;
		ahead: number;
		minute: number;
	};
	/** All ten players. Missing from reviews written before it existed. */
	scoreboard?: ScoreRow[];
}

export interface ItemReview {
	schema: 'howl.item_review/1';
	playerId: number;
	team: Side;
	playForwardS: number;
	/** True when the evidence numbers are made up for a sample. */
	illustrative: boolean;
	evidence: { games: number; patches: string[] };
	moments: ItemMoment[];
	replay: GameReplay;
}

const samples = import.meta.glob<ItemReview>('./samples/items/*.json', {
	eager: true,
	import: 'default'
});

// Players' own games are read only by the dev server on the owner's machine.
// A production build drops this branch, so they can't be deployed by accident.
const local = import.meta.env.DEV
	? import.meta.glob<ItemReview>('/local-reviews/*.json', { eager: true, import: 'default' })
	: {};

export const itemReviews: ItemReview[] = [...Object.values(local), ...Object.values(samples)];

export function reviewId(r: ItemReview): string {
	return `${r.replay.matchId}-${r.playerId}`;
}

export function getItemReview(id: string): ItemReview | undefined {
	return itemReviews.find((r) => reviewId(r) === id);
}

/** The moment worth opening first: a clear one if there is one, else the latest. */
export function firstMoment(r: ItemReview): number {
	const clear = r.moments.findIndex((m) => m.verdict === 'clear');
	return clear >= 0 ? clear : r.moments.length - 1;
}

/** Log-odds change as points of win chance from where the team stood. */
export function points(ahead: number, logOdds: number): number {
	const p = (z: number) => 1 / (1 + Math.exp(-z));
	return Math.round(100 * (p(ahead + logOdds) - p(ahead)));
}

/**
 * The recorded fact that bears on an option. It points at evidence the player
 * could check in game and makes no claim about the result.
 */
export function clue(review: ItemReview, moment: ItemMoment, job: ItemJob): string | null {
	const s = moment.situation;
	const rows = moment.scoreboard ?? [];
	const me = rows.find((r) => r.id === review.playerId);
	const foes = rows.filter((r) => participantById(review.replay, r.id)?.team !== review.team);
	const extreme = (key: 'armor' | 'mr' | 'vamp', end: 'most' | 'least') => {
		const sorted = [...foes].sort((a, b) => a[key] - b[key]);
		const row = end === 'most' ? sorted.at(-1) : sorted[0];
		const who = row && participantById(review.replay, row.id);
		return who ? { name: championName(who.champion), value: row[key] } : null;
	};
	const physical = Math.round(s.enemy_physical_share * 100);
	switch (job) {
		case 'antiheal': {
			const top = extreme('vamp', 'most');
			const sum = `Their life steal and omnivamp add up to ${Math.round(s.enemy_sustain)}%.`;
			return top && top.value > 0 ? `${sum} ${top.name} has ${top.value}%.` : sum;
		}
		case 'pen':
		case 'flatpen': {
			const magic = !!me && me.magic > me.physical;
			const end = job === 'pen' ? 'most' : 'least';
			const who = extreme(magic ? 'mr' : 'armor', end);
			const kind = magic ? 'magic resist' : 'armor';
			const average = Math.round(magic ? s.enemy_mr : s.enemy_armor);
			return `They average ${average} ${kind}.${who ? ` ${who.name} has the ${end}, ${who.value}.` : ''}`;
		}
		case 'armor':
			return `${physical}% of their damage so far is physical. You have ${Math.round(s.own_armor)} armor.`;
		case 'mr':
			return `${100 - physical}% of their damage so far is magic. You have ${Math.round(s.own_mr)} magic resist.`;
		case 'damage':
		case 'bruiser':
			return `They average ${Math.round(s.enemy_health).toLocaleString('en-US')} health.`;
		default:
			return null;
	}
}

export function signed(n: number): string {
	return n > 0 ? `+${n}` : n < 0 ? `−${-n}` : '0';
}

export function itemIconUrl(id: number, patch: string): string {
	const [major, minor] = patch.split('.');
	return `https://ddragon.leagueoflegends.com/cdn/${major}.${minor}.1/img/item/${id}.png`;
}
