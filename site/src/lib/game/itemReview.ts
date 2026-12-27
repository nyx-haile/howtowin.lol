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

export function signed(n: number): string {
	return n > 0 ? `+${n}` : n < 0 ? `−${-n}` : '0';
}

export function itemIconUrl(id: number, patch: string): string {
	const [major, minor] = patch.split('.');
	return `https://ddragon.leagueoflegends.com/cdn/${major}.${minor}.1/img/item/${id}.png`;
}
