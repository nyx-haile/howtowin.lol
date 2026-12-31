<script lang="ts">
	import Portrait from '$lib/game/components/Portrait.svelte';
	import { championName } from '$lib/game/champions';
	import { amount, type Finding, type GameRow } from '../report';

	/** One habit in every game, beside what is normal for that champion and rank. */
	export let finding: Finding;
	export let games: GameRow[];
	export let patch: string;
	export let tier: string;

	const H = 170;
	const PAD = { top: 14, bottom: 8, left: 52, right: 8 };
	let width = 640;
	let active: number | null = null;

	$: n = finding.games.length;
	$: values = finding.games.flatMap((g) => [g.value, g.normal]);
	// Dots compare by position, so the scale starts near the lowest game, not at zero.
	$: step = niceStep(Math.max(...values) - Math.min(...values));
	$: bottom = Math.floor(Math.min(...values) / step) * step;
	$: top = Math.max(bottom + step, Math.ceil(Math.max(...values) / step) * step);
	$: ticks = Array.from(
		{ length: Math.round((top - bottom) / step) + 1 },
		(_, i) => bottom + i * step
	);
	$: slot = (width - PAD.left - PAD.right) / n;
	$: x = (i: number) => PAD.left + slot * (i + 0.5);
	$: y = (v: number) => PAD.top + (1 - (v - bottom) / (top - bottom)) * (H - PAD.top - PAD.bottom);
	$: worse = (g: Finding['games'][number]) => (g.value - g.normal) * finding.better < 0;
	$: icon = Math.max(12, Math.min(26, slot - 3));
	$: shown = active === null ? null : finding.games[active];

	function niceStep(range: number): number {
		const raw = Math.max(range, 1e-6) / 3;
		const unit = 10 ** Math.floor(Math.log10(raw));
		return [1, 2, 5, 10].map((m) => m * unit).find((s) => s >= raw)!;
	}
	function move(e: PointerEvent) {
		const box = (e.currentTarget as SVGElement).getBoundingClientRect();
		const i = Math.floor((e.clientX - box.left - PAD.left) / slot);
		active = i >= 0 && i < n ? i : null;
	}
</script>

<figure bind:clientWidth={width}>
	<figcaption>
		<span>{finding.name}, game by game</span>
		<span class="key">
			<i class="dot" /> you
			<i class="tick" /> normal for {tier} on that champion
		</span>
	</figcaption>
	<!-- The table below carries the same numbers for keyboards and screen readers. -->
	<svg
		{width}
		height={H}
		aria-hidden="true"
		on:pointermove={move}
		on:pointerleave={() => (active = null)}
	>
		{#each ticks as t (t)}
			<line x1={PAD.left} x2={width - PAD.right} y1={y(t)} y2={y(t)} class="grid" />
			<text x={PAD.left - 8} y={y(t) + 4} class="axis"
				>{t.toLocaleString('en-US', { maximumFractionDigits: 1 })}</text
			>
		{/each}
		{#each finding.games as g, i (g.game)}
			{#if active === i}
				<rect x={x(i) - slot / 2} y={PAD.top - 8} width={slot} height={H - PAD.top} class="hover" />
			{/if}
			<line
				x1={x(i)}
				x2={x(i)}
				y1={y(g.normal)}
				y2={y(g.value)}
				class="stem"
				class:worse={worse(g)}
			/>
			<line
				x1={x(i) - Math.min(9, slot / 2 - 1)}
				x2={x(i) + Math.min(9, slot / 2 - 1)}
				y1={y(g.normal)}
				y2={y(g.normal)}
				class="normal"
			/>
			<circle cx={x(i)} cy={y(g.value)} r="5" class:worse={worse(g)} />
		{/each}
	</svg>
	<div
		class="faces"
		style="padding-left:{PAD.left}px;padding-right:{PAD.right}px"
		aria-hidden="true"
	>
		{#each finding.games as g, i (g.game)}
			<span class:active={active === i}>
				<Portrait champion={games[g.game].champion} {patch} team={games[g.game].side} size={icon} />
				<b class:won={games[g.game].won}>{games[g.game].won ? 'W' : 'L'}</b>
			</span>
		{/each}
	</div>
	<p class="readout">
		{#if shown}
			Game {shown.game + 1}, {championName(games[shown.game].champion)}: {amount(
				finding,
				shown.value
			)}. Normal is {amount(finding, shown.normal)}.
		{:else}
			Oldest game on the left.
		{/if}
	</p>
	<details>
		<summary>Show as a table</summary>
		<table>
			<thead><tr><th>Game</th><th>Result</th><th>You</th><th>Normal</th></tr></thead>
			<tbody>
				{#each finding.games as g (g.game)}
					<tr>
						<td>{g.game + 1}. {championName(games[g.game].champion)}</td>
						<td>{games[g.game].won ? 'Win' : 'Loss'}</td>
						<td>{amount(finding, g.value)}</td>
						<td>{amount(finding, g.normal)}</td>
					</tr>
				{/each}
			</tbody>
		</table>
	</details>
</figure>

<style>
	figure {
		min-width: 0;
	}
	figcaption {
		display: flex;
		flex-wrap: wrap;
		justify-content: space-between;
		gap: 2px 16px;
		font-size: 0.9rem;
	}
	.key {
		color: var(--text-muted);
	}
	.key i {
		display: inline-block;
		margin: 0 4px 0 10px;
		vertical-align: middle;
	}
	.key .dot {
		width: 10px;
		height: 10px;
		border-radius: 50%;
		background: #d98a0b;
	}
	.key .tick {
		width: 14px;
		height: 2px;
		background: #b4b4c4;
	}
	svg {
		display: block;
		touch-action: pan-y;
	}
	.grid {
		stroke: #20202e;
	}
	.axis {
		fill: #9a9aa8;
		font-size: 12px;
		text-anchor: end;
	}
	.hover {
		fill: var(--bg-hover);
	}
	.stem {
		stroke: #4a4a5c;
		stroke-width: 2;
	}
	.stem.worse {
		stroke: #7a5312;
	}
	.normal {
		stroke: #b4b4c4;
		stroke-width: 2;
	}
	circle {
		fill: #77778a;
		stroke: var(--bg);
		stroke-width: 2;
	}
	circle.worse {
		fill: #d98a0b;
	}
	.faces {
		display: flex;
	}
	.faces > span {
		flex: 1 1 0;
		min-width: 0;
		display: grid;
		justify-items: center;
		line-height: 1.2;
	}
	.faces b {
		font-size: 0.75rem;
		font-weight: 500;
		color: var(--text-muted);
	}
	.faces b.won {
		color: var(--text);
	}
	.readout {
		color: #a5a5b4;
		font-size: 0.9rem;
		min-height: 1.6em;
		margin-top: 4px;
	}
	details {
		font-size: 0.9rem;
	}
	summary {
		color: #a5a5b4;
		cursor: pointer;
		width: fit-content;
	}
	table {
		border-collapse: collapse;
		margin-top: 6px;
	}
	th,
	td {
		text-align: left;
		padding: 3px 18px 3px 0;
		border-bottom: 1px solid var(--border);
		font-weight: 400;
		font-variant-numeric: tabular-nums;
	}
</style>
