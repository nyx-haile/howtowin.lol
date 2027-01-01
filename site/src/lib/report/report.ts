import type { GameReplay, Side } from '$lib/game/types';

/** One player's coaching report. Written by code/player_report/report.py. */
export interface Moment {
	game: number;
	/** Second the replay pauses on. */
	t: number;
	until?: number;
	text: string;
	/** Second and estimated team win chance, before and after. */
	swing: [number, number, number, number] | null;
}

export interface Finding {
	key: string;
	title: string;
	name: string;
	unit: string;
	why: string;
	digits: number;
	/** 1 when players of higher ranks have more of it, -1 when they have less. */
	better: 1 | -1;
	you: number;
	peers: number;
	above: number | null;
	games: { game: number; value: number; normal: number }[];
	wrong_side: number;
	measured: number;
	split: {
		a: string;
		b: string;
		a_value: string;
		a_games: number;
		b_value: string;
		b_games: number;
	} | null;
	/** Deaths before 14:00, when they are the likelier cause of low farm. */
	root?: { you: number; peers: number } | null;
	shape: { key: string; title: string; unit: string; you: number; peers: number } | null;
	moments: Moment[];
	cue: string | null;
	goal: string | null;
}

export interface GameRow {
	champion: string;
	rival: string;
	won: boolean;
	minutes: number;
	deaths: number;
	side: Side;
	seat: number;
}

export interface PlayerReport {
	schema: 'howl.player_report/1';
	/** True when the games are made up for a sample. */
	illustrative: boolean;
	player: {
		label: string;
		role: string;
		role_name: string;
		tier: string;
		next_tier: string | null;
		games: number;
		wins: number;
		other_games: number;
		/** How many of the games are normal draft, not ranked. */
		normals?: number;
		patches: string[];
	};
	focus: Finding[];
	/** Far from normal, but with no proven link to rank. */
	unusual?: Finding[];
	strengths: Finding[];
	ordinary: { name: string; you: string; peers: string }[];
	unproven: string[];
	curve: { you: number[]; peers: number[]; above: number[] | null } | null;
	champions: {
		pool: { champion: string; games: number; wins: number; gold14: number }[];
		try: {
			champion: string;
			because: string;
			share: number;
			everyone: number;
			fit: string | null;
		}[];
	};
	deaths: { game: number; t: number; x: number; y: number; deep: boolean }[];
	games: GameRow[];
	replays: Record<string, GameReplay>;
	evidence: { games: number; patches: string[]; same_season: boolean };
}

const samples = import.meta.glob<PlayerReport>('./samples/*.json', {
	eager: true,
	import: 'default'
});

// Real players' reports are read only by the dev server on the owner's machine.
// A production build drops this branch, so they can't be deployed by accident.
const local = import.meta.env.DEV
	? import.meta.glob<PlayerReport>('/local-reports/*.json', { eager: true, import: 'default' })
	: {};

const id = (path: string) => path.split('/').pop()!.replace('.json', '');

export const reports: { id: string; report: PlayerReport }[] = [
	...Object.entries(local),
	...Object.entries(samples)
].map(([path, report]) => ({ id: id(path), report }));

export function getReport(wanted: string): PlayerReport | undefined {
	return reports.find((r) => r.id === wanted)?.report;
}

export function tierName(tier: string): string {
	return tier[0] + tier.slice(1).toLowerCase();
}

/** "976 gold", "12%", "7.2 CS a minute" */
export function amount(f: Finding, n: number): string {
	const text = n.toLocaleString('en-US', {
		minimumFractionDigits: f.digits,
		maximumFractionDigits: f.digits
	});
	return f.unit === '%' ? `${text}%` : `${text} ${f.unit}`;
}
