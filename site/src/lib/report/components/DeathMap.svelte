<script lang="ts">
	import { RIFT_SIZE } from '$lib/game/rift';
	import { MAP_ART, mapUrl } from '$lib/game/champions';
	import { clock } from '$lib/game/replay';
	import type { GameRow, PlayerReport } from '../report';

	/** Every death across the games, turned so the player's base is always bottom left. */
	export let deaths: PlayerReport['deaths'];
	export let games: GameRow[];
	export let patch: string;

	const S = RIFT_SIZE;
	let phase: 'all' | 'lane' | 'late' = 'all';
	$: shown = deaths
		.filter((d) => phase === 'all' || (phase === 'lane') === d.t < 840)
		.map((d) => ({
			...d,
			// Red side: a half turn puts their base where blue's is.
			x: games[d.game].side === 'blue' ? d.x : 14870 - d.x,
			y: games[d.game].side === 'blue' ? d.y : 14870 - d.y
		}));
	$: enemyHalf = shown.filter((d) => d.x + d.y > 14870).length;
</script>

<figure>
	<div class="tabs" role="group" aria-label="Which deaths">
		{#each [['all', 'All game'], ['lane', 'Before 14:00'], ['late', 'After 14:00']] as [key, label] (key)}
			<button
				aria-pressed={phase === key}
				on:click={() => (phase = key === 'lane' ? 'lane' : key === 'late' ? 'late' : 'all')}
				>{label}</button
			>
		{/each}
	</div>
	<svg
		viewBox="0 0 {S} {S}"
		role="img"
		aria-label="{shown.length} deaths on the map, {enemyHalf} in the enemy half"
	>
		<rect width={S} height={S} fill="#10141a" />
		<image
			href={mapUrl(patch)}
			x={MAP_ART.left}
			y={S - MAP_ART.top}
			width={MAP_ART.width}
			height={MAP_ART.height}
			preserveAspectRatio="none"
			opacity="0.55"
		/>
		{#each shown as d (`${d.game}-${d.t}`)}
			<circle cx={d.x} cy={S - d.y} r="230">
				<title>Game {d.game + 1}, {clock(d.t)}</title>
			</circle>
		{/each}
	</svg>
	<figcaption>
		{shown.length} deaths in {games.length} games, {enemyHalf} of them in the enemy half. Your base is
		always bottom left.
	</figcaption>
</figure>

<style>
	figure {
		max-width: 440px;
	}
	svg {
		display: block;
		width: 100%;
		border-radius: 8px;
	}
	circle {
		fill: #f59e0b;
		fill-opacity: 0.75;
		stroke: #0a0a0f;
		stroke-width: 60;
	}
	.tabs {
		display: flex;
		gap: 6px;
		margin-bottom: 8px;
	}
	button {
		font: inherit;
		font-size: 0.9rem;
		min-height: 40px;
		padding: 4px 12px;
		border-radius: 8px;
		border: 1px solid var(--border);
		background: none;
		color: #a5a5b4;
		cursor: pointer;
	}
	button[aria-pressed='true'] {
		background: var(--bg-hover);
		color: var(--text);
		border-color: var(--accent);
	}
	button:focus-visible {
		outline: 2px solid var(--gold);
	}
	figcaption {
		font-size: 0.9rem;
		color: #a5a5b4;
		margin-top: 8px;
	}
</style>
